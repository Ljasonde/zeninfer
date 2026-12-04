#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "gguf.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace zen {

namespace {
Impl g_impl = Impl::Scalar;
std::unique_ptr<ThreadPool> g_pool;

static inline float fast_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return f16_to_f32(h);
#endif
}

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 t = _mm_add_ps(lo, hi);
    const __m128 t2 = _mm_add_ps(t, _mm_movehl_ps(t, t));
    const __m128 t3 = _mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1));
    return _mm_cvtss_f32(t3);
}

// Compute sum_{i=0..31} vw[i] * vx[i] as 8 x int32 lanes, exact even if vw[i] == -128
// because vx[i] is clamped to [-127, 127]. Max |maddubs| = 2*128*127 = 32512 <= 32767.
static inline __m256 mul_sum_i8_pairs_float(__m256i vw, __m256i vx) {
    const __m256i aw = _mm256_sign_epi8(vw, vw);
    const __m256i sx = _mm256_sign_epi8(vx, vw);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i p32 = _mm256_madd_epi16(p16, ones);
    return _mm256_cvtepi32_ps(p32);
}

// Unpack 16 bytes of Q4_0 nibbles into 32 signed int8 values in [-8, 7]:
// low nibbles -> lanes 0..15, high nibbles -> lanes 16..31.
static inline __m256i unpack_q4_0_block(const uint8_t* qs) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m256i packed = _mm256_set_m128i(hi, lo);
    return _mm256_sub_epi8(packed, _mm256_set1_epi8(8));
}
#endif

}  // namespace

const char* impl_name(Impl impl) {
    switch (impl) {
        case Impl::Scalar: return "scalar";
        case Impl::Avx2: return "avx2";
        case Impl::Avx2Int8: return "avx2-int8";
    }
    return "?";
}

bool cpu_has_avx2() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

void set_impl(Impl impl) {
    g_impl = ((impl == Impl::Avx2 || impl == Impl::Avx2Int8) && !cpu_has_avx2()) ? Impl::Scalar : impl;
}

Impl impl() { return g_impl; }

// ------------------------------------------------------------------ activation quant

void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
#if defined(__AVX2__)
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + 24));
        __m256 vm = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        amax = _mm_cvtss_f32(m128);
#else
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
#endif
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lrintf(xb[i] * id));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[b].qs[i] = static_cast<int8_t>(v);
        }
    }
}

// ------------------------------------------------------------------ dot f32

float dot_f32_scalar(const float* a, const float* b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(acc);
}

float dot_f32_avx2(const float* a, const float* b, int64_t n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    const __m256 s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    double total = static_cast<double>(hsum256_ps(s));
    for (; i < n; ++i) total += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(total);
#else
    return dot_f32_scalar(a, b, n);
#endif
}

// ------------------------------------------------------------------ dot Q8_0

float dot_q8_0_f32_scalar(const uint8_t* row_q8, const float* x, int64_t n) {
    const int64_t nb = n / 32;
    double acc = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q8 + b * 34;
        const double d = static_cast<double>(fast_f16_to_f32(read_le<uint16_t>(blk)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * 32;
        double bsum = 0.0;
        for (int i = 0; i < 32; ++i) {
            bsum += static_cast<double>(qs[i]) * static_cast<double>(xb[i]);
        }
        acc += d * bsum;
    }
    return static_cast<float>(acc);
}

float dot_q8_0_f32_avx2(const uint8_t* row_q8, const float* x, int64_t n) {
#if defined(__AVX2__)
    const int64_t nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q8 + b * 34;
        const __m256 vd = _mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(blk)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * 32;

        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs))));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));

        __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
        __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xb + 8));
        p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), p0);
        p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), p1);
        acc = _mm256_fmadd_ps(vd, _mm256_add_ps(p0, p1), acc);
    }
    return hsum256_ps(acc);
#else
    return dot_q8_0_f32_scalar(row_q8, x, n);
#endif
}

float dot_q8_0_q8_0_avx2(const uint8_t* row_q8, const BlockQ8_0* x_q8, int64_t n) {
#if defined(__AVX2__)
    const int64_t nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q8 + b * 34;
        const float d = fast_f16_to_f32(read_le<uint16_t>(blk)) * x_q8[b].d;
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[b].qs));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8_pairs_float(vw, vx), acc);
    }
    return hsum256_ps(acc);
#else
    const int64_t nb = n / 32;
    double acc = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q8 + b * 34;
        const double d = static_cast<double>(fast_f16_to_f32(read_le<uint16_t>(blk))) * static_cast<double>(x_q8[b].d);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(qs[i]) * static_cast<int32_t>(x_q8[b].qs[i]);
        acc += d * static_cast<double>(s);
    }
    return static_cast<float>(acc);
#endif
}

// ------------------------------------------------------------------ dot Q4_0

float dot_q4_0_f32_scalar(const uint8_t* row_q4, const float* x, int64_t n) {
    const int64_t nb = n / 32;
    double acc = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q4 + b * 18;
        const double d = static_cast<double>(fast_f16_to_f32(read_le<uint16_t>(blk)));
        const uint8_t* qs = blk + 2;
        const float* xb = x + b * 32;
        double bsum = 0.0;
        for (int i = 0; i < 16; ++i) {
            const int v0 = static_cast<int>(qs[i] & 0x0F) - 8;
            const int v1 = static_cast<int>(qs[i] >> 4) - 8;
            bsum += static_cast<double>(v0) * static_cast<double>(xb[i]);
            bsum += static_cast<double>(v1) * static_cast<double>(xb[i + 16]);
        }
        acc += d * bsum;
    }
    return static_cast<float>(acc);
}

float dot_q4_0_f32_avx2(const uint8_t* row_q4, const float* x, int64_t n) {
#if defined(__AVX2__)
    const int64_t nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q4 + b * 18;
        const __m256 vd = _mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(blk)));
        const __m256i q8 = unpack_q4_0_block(blk + 2);
        const __m128i lo128 = _mm256_castsi256_si128(q8);
        const __m128i hi128 = _mm256_extracti128_si256(q8, 1);
        const float* xb = x + b * 32;

        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));

        __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
        __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xb + 8));
        p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), p0);
        p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), p1);
        acc = _mm256_fmadd_ps(vd, _mm256_add_ps(p0, p1), acc);
    }
    return hsum256_ps(acc);
#else
    return dot_q4_0_f32_scalar(row_q4, x, n);
#endif
}

float dot_q4_0_q8_0_avx2(const uint8_t* row_q4, const BlockQ8_0* x_q8, int64_t n) {
#if defined(__AVX2__)
    const int64_t nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q4 + b * 18;
        const float d = fast_f16_to_f32(read_le<uint16_t>(blk)) * x_q8[b].d;
        const __m256i vw = unpack_q4_0_block(blk + 2);
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[b].qs));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8_pairs_float(vw, vx), acc);
    }
    return hsum256_ps(acc);
#else
    const int64_t nb = n / 32;
    double acc = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_q4 + b * 18;
        const double d = static_cast<double>(fast_f16_to_f32(read_le<uint16_t>(blk))) * static_cast<double>(x_q8[b].d);
        const uint8_t* qs = blk + 2;
        int32_t s = 0;
        for (int i = 0; i < 16; ++i) {
            s += (static_cast<int32_t>(qs[i] & 0x0F) - 8) * static_cast<int32_t>(x_q8[b].qs[i]);
            s += (static_cast<int32_t>(qs[i] >> 4) - 8) * static_cast<int32_t>(x_q8[b].qs[i + 16]);
        }
        acc += d * static_cast<double>(s);
    }
    return static_cast<float>(acc);
#endif
}

// --------------------------------------------------------------- 2-row tiled quantized matvec helpers

namespace {

void matvec_q8_0_q8_0_range(float* y, const BlockQ8_0* x_q8, const uint8_t* w,
                            int64_t begin, int64_t end, int64_t n_in) {
    const int64_t nb = n_in / 32;
    const int64_t row_bytes = nb * 34;
    int64_t o = begin;
#if defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    for (; o + 3 < end; o += 4) {
        const uint8_t* r0 = w + o * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float dx = x_q8[b].d;
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[b].qs));
            const int64_t off = b * 34;
            const uint8_t* b0 = r0 + off;
            const uint8_t* b1 = r1 + off;
            const uint8_t* b2 = r2 + off;
            const uint8_t* b3 = r3 + off;
            const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2));
            const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2));
            const __m256i vw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + 2));
            const __m256i vw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + 2));

            const __m256 p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)), ones));
            const __m256 p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)), ones));
            const __m256 p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)), ones));
            const __m256 p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)), ones));

            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b0)) * dx), p0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b1)) * dx), p1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b2)) * dx), p2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b3)) * dx), p3, acc3);
        }
        y[o] = hsum256_ps(acc0);
        y[o + 1] = hsum256_ps(acc1);
        y[o + 2] = hsum256_ps(acc2);
        y[o + 3] = hsum256_ps(acc3);
    }
#endif
    for (; o < end; ++o) {
        y[o] = dot_q8_0_q8_0_avx2(w + o * row_bytes, x_q8, n_in);
    }
}

void matvec_q4_0_q8_0_range(float* y, const BlockQ8_0* x_q8, const uint8_t* w,
                            int64_t begin, int64_t end, int64_t n_in) {
    const int64_t nb = n_in / 32;
    const int64_t row_bytes = nb * 18;
    int64_t o = begin;
#if defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    for (; o + 3 < end; o += 4) {
        const uint8_t* r0 = w + o * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float dx = x_q8[b].d;
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q8[b].qs));
            const int64_t off = b * 18;
            const uint8_t* b0 = r0 + off;
            const uint8_t* b1 = r1 + off;
            const uint8_t* b2 = r2 + off;
            const uint8_t* b3 = r3 + off;
            const __m256i vw0 = unpack_q4_0_block(b0 + 2);
            const __m256i vw1 = unpack_q4_0_block(b1 + 2);
            const __m256i vw2 = unpack_q4_0_block(b2 + 2);
            const __m256i vw3 = unpack_q4_0_block(b3 + 2);

            const __m256 p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)), ones));
            const __m256 p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)), ones));
            const __m256 p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)), ones));
            const __m256 p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)), ones));

            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b0)) * dx), p0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b1)) * dx), p1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b2)) * dx), p2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(b3)) * dx), p3, acc3);
        }
        y[o] = hsum256_ps(acc0);
        y[o + 1] = hsum256_ps(acc1);
        y[o + 2] = hsum256_ps(acc2);
        y[o + 3] = hsum256_ps(acc3);
    }
#endif
    for (; o < end; ++o) {
        y[o] = dot_q4_0_q8_0_avx2(w + o * row_bytes, x_q8, n_in);
    }
}

void matvec_q8_0_f32_avx2_range(float* y, const float* x, const uint8_t* w,
                                int64_t begin, int64_t end, int64_t n_in) {
    const int64_t nb = n_in / 32;
    const int64_t row_bytes = nb * 34;
    int64_t o = begin;
#if defined(__AVX2__)
    for (; o + 3 < end; o += 4) {
        const uint8_t* r0 = w + o * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            const int64_t off = b * 34;
            auto acc_row = [&](const uint8_t* blk, __m256& acc) {
                const __m256 vd = _mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(blk)));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs))));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
                __m256 p0 = _mm256_fmadd_ps(w2, x2, _mm256_mul_ps(w0, x0));
                __m256 p1 = _mm256_fmadd_ps(w3, x3, _mm256_mul_ps(w1, x1));
                acc = _mm256_fmadd_ps(vd, _mm256_add_ps(p0, p1), acc);
            };
            acc_row(r0 + off, acc0);
            acc_row(r1 + off, acc1);
            acc_row(r2 + off, acc2);
            acc_row(r3 + off, acc3);
        }
        y[o] = hsum256_ps(acc0);
        y[o + 1] = hsum256_ps(acc1);
        y[o + 2] = hsum256_ps(acc2);
        y[o + 3] = hsum256_ps(acc3);
    }
#endif
    for (; o < end; ++o) y[o] = dot_q8_0_f32_avx2(w + o * row_bytes, x, n_in);
}

void matvec_q4_0_f32_avx2_range(float* y, const float* x, const uint8_t* w,
                                int64_t begin, int64_t end, int64_t n_in) {
    const int64_t nb = n_in / 32;
    const int64_t row_bytes = nb * 18;
    int64_t o = begin;
#if defined(__AVX2__)
    for (; o + 3 < end; o += 4) {
        const uint8_t* r0 = w + o * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            const int64_t off = b * 18;
            auto acc_row = [&](const uint8_t* blk, __m256& acc) {
                const __m256 vd = _mm256_set1_ps(fast_f16_to_f32(read_le<uint16_t>(blk)));
                const __m256i q8 = unpack_q4_0_block(blk + 2);
                const __m128i lo128 = _mm256_castsi256_si128(q8);
                const __m128i hi128 = _mm256_extracti128_si256(q8, 1);
                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
                __m256 p0 = _mm256_fmadd_ps(w2, x2, _mm256_mul_ps(w0, x0));
                __m256 p1 = _mm256_fmadd_ps(w3, x3, _mm256_mul_ps(w1, x1));
                acc = _mm256_fmadd_ps(vd, _mm256_add_ps(p0, p1), acc);
            };
            acc_row(r0 + off, acc0);
            acc_row(r1 + off, acc1);
            acc_row(r2 + off, acc2);
            acc_row(r3 + off, acc3);
        }
        y[o] = hsum256_ps(acc0);
        y[o + 1] = hsum256_ps(acc1);
        y[o + 2] = hsum256_ps(acc2);
        y[o + 3] = hsum256_ps(acc3);
    }
#endif
    for (; o < end; ++o) y[o] = dot_q4_0_f32_avx2(w + o * row_bytes, x, n_in);
}

}  // namespace

// --------------------------------------------------------------- matvec

void matvec_f32_impl(float* y, const float* x, const float* w, int64_t n_out, int64_t n_in, Impl use) {
    if (use == Impl::Avx2 || use == Impl::Avx2Int8) {
        for (int64_t o = 0; o < n_out; ++o) y[o] = dot_f32_avx2(w + o * n_in, x, n_in);
        return;
    }
    for (int64_t o = 0; o < n_out; ++o) y[o] = dot_f32_scalar(w + o * n_in, x, n_in);
}

void matvec_f32(float* y, const float* x, const float* w, int64_t n_out, int64_t n_in) {
    ThreadPool* p = g_pool.get();
    if (!p || p->size() <= 1 || n_out < p->size() * 2) {
        matvec_f32_impl(y, x, w, n_out, n_in, g_impl);
        return;
    }
    const Impl use = g_impl;
    p->run(n_out, [&](int64_t begin, int64_t end) {
        matvec_f32_impl(y + begin, x, w + begin * n_in, end - begin, n_in, use);
    });
}

void matvec_q8_0(float* y, const float* x, const uint8_t* w, int64_t n_out, int64_t n_in) {
    const int64_t row_bytes = (n_in / 32) * 34;
    const Impl use = g_impl;
    ThreadPool* p = g_pool.get();

    if (use == Impl::Avx2Int8) {
        const int64_t nb = n_in / 32;
        alignas(32) BlockQ8_0 stack_buf[256];
        std::vector<BlockQ8_0> heap_buf;
        BlockQ8_0* x_q8 = stack_buf;
        if (nb > 256) {
            heap_buf.resize(static_cast<size_t>(nb));
            x_q8 = heap_buf.data();
        }
        quantize_row_q8_0(x, x_q8, n_in);
        if (!p || p->size() <= 1 || n_out < p->size() * 2) {
            matvec_q8_0_q8_0_range(y, x_q8, w, 0, n_out, n_in);
        } else {
            p->run(n_out, [&](int64_t begin, int64_t end) {
                matvec_q8_0_q8_0_range(y, x_q8, w, begin, end, n_in);
            });
        }
        return;
    }

    auto run_range = [&](int64_t begin, int64_t end) {
        if (use == Impl::Avx2) {
            matvec_q8_0_f32_avx2_range(y, x, w, begin, end, n_in);
        } else {
            for (int64_t o = begin; o < end; ++o) y[o] = dot_q8_0_f32_scalar(w + o * row_bytes, x, n_in);
        }
    };
    if (!p || p->size() <= 1 || n_out < p->size() * 2) {
        run_range(0, n_out);
    } else {
        p->run(n_out, run_range);
    }
}

void matvec_q4_0(float* y, const float* x, const uint8_t* w, int64_t n_out, int64_t n_in) {
    const int64_t row_bytes = (n_in / 32) * 18;
    const Impl use = g_impl;
    ThreadPool* p = g_pool.get();

    if (use == Impl::Avx2Int8) {
        const int64_t nb = n_in / 32;
        alignas(32) BlockQ8_0 stack_buf[256];
        std::vector<BlockQ8_0> heap_buf;
        BlockQ8_0* x_q8 = stack_buf;
        if (nb > 256) {
            heap_buf.resize(static_cast<size_t>(nb));
            x_q8 = heap_buf.data();
        }
        quantize_row_q8_0(x, x_q8, n_in);
        if (!p || p->size() <= 1 || n_out < p->size() * 2) {
            matvec_q4_0_q8_0_range(y, x_q8, w, 0, n_out, n_in);
        } else {
            p->run(n_out, [&](int64_t begin, int64_t end) {
                matvec_q4_0_q8_0_range(y, x_q8, w, begin, end, n_in);
            });
        }
        return;
    }

    auto run_range = [&](int64_t begin, int64_t end) {
        if (use == Impl::Avx2) {
            matvec_q4_0_f32_avx2_range(y, x, w, begin, end, n_in);
        } else {
            for (int64_t o = begin; o < end; ++o) y[o] = dot_q4_0_f32_scalar(w + o * row_bytes, x, n_in);
        }
    };
    if (!p || p->size() <= 1 || n_out < p->size() * 2) {
        run_range(0, n_out);
    } else {
        p->run(n_out, run_range);
    }
}

// ------------------------------------------------------------------ pool

struct ThreadPool::State {
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    uint64_t epoch = 0;
    int remaining = 0;
    int parts = 1;
    int64_t n = 0;
    const std::function<void(int64_t, int64_t)>* fn = nullptr;
    bool stop = false;
};

ThreadPool::ThreadPool(int n_threads) : s_(new State()), parts_(std::max(1, n_threads)) {
    s_->parts = parts_;
    s_->workers.reserve(static_cast<size_t>(parts_ - 1));
    for (int i = 1; i < parts_; ++i) {
        s_->workers.emplace_back([this, i] {
            uint64_t seen = 0;
            for (;;) {
                const std::function<void(int64_t, int64_t)>* fn = nullptr;
                int64_t n = 0;
                int part = 0, parts = 1;
                {
                    std::unique_lock<std::mutex> lk(s_->m);
                    s_->work_cv.wait(lk, [&] { return s_->stop || s_->epoch != seen; });
                    if (s_->stop) return;
                    seen = s_->epoch;
                    fn = s_->fn;
                    n = s_->n;
                    parts = s_->parts;
                    part = i;
                }
                const int64_t b = n * part / parts;
                const int64_t e = n * (part + 1) / parts;
                (*fn)(b, e);
                {
                    std::lock_guard<std::mutex> lk(s_->m);
                    if (--s_->remaining == 0) s_->done_cv.notify_one();
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(s_->m);
        s_->stop = true;
    }
    s_->work_cv.notify_all();
    for (auto& t : s_->workers) t.join();
    delete s_;
}

void ThreadPool::run(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
    if (parts_ <= 1 || n <= 1) {
        fn(0, n);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(s_->m);
        s_->fn = &fn;
        s_->n = n;
        s_->parts = parts_;
        s_->remaining = parts_ - 1;
        ++s_->epoch;
    }
    s_->work_cv.notify_all();
    fn(0, n / parts_);
    std::unique_lock<std::mutex> lk(s_->m);
    s_->done_cv.wait(lk, [&] { return s_->remaining == 0; });
}

void set_threads(int n_threads) {
    const int want = std::max(1, n_threads);
    if (g_pool && g_pool->size() == want) return;
    g_pool.reset(want > 1 ? new ThreadPool(want) : nullptr);
}

int threads() { return g_pool ? g_pool->size() : 1; }

ThreadPool* pool() { return g_pool.get(); }

}  // namespace zen
