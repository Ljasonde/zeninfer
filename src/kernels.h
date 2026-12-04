// Kernels and the thread pool behind them.
//
// Scalar paths are the exact reference (double accumulation). Avx2 paths fuse
// dequantization + FMA in float32 registers; Avx2Int8 quantizes activations
// once per matvec into symmetric Q8_0 (clamped to [-127, 127]) and computes
// integer SIMD dot products with 2-row register tiling.
#pragma once

#include <cstdint>
#include <functional>

namespace zen {

enum class Impl { Scalar, Avx2, Avx2Int8 };

const char* impl_name(Impl impl);
bool cpu_has_avx2();

// Process-wide selection, set once from the CLI (and from ZEN_IMPL / ZEN_THREADS).
void set_impl(Impl impl);
Impl impl();

// Symmetric activation quantization block (32 elements, qs clamped to [-127, 127]).
struct alignas(32) BlockQ8_0 {
    int8_t qs[32];
    float d;
};

void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t n);

// y[o] = sum_i x[i] * w[o * n_in + i]
void matvec_f32(float* y, const float* x, const float* w, int64_t n_out, int64_t n_in);
void matvec_f32_impl(float* y, const float* x, const float* w, int64_t n_out, int64_t n_in, Impl impl);

void matvec_q8_0(float* y, const float* x, const uint8_t* w, int64_t n_out, int64_t n_in);
void matvec_q4_0(float* y, const float* x, const uint8_t* w, int64_t n_out, int64_t n_in);

float dot_f32_scalar(const float* a, const float* b, int64_t n);
float dot_f32_avx2(const float* a, const float* b, int64_t n);

float dot_q8_0_f32_scalar(const uint8_t* row_q8, const float* x, int64_t n);
float dot_q8_0_f32_avx2(const uint8_t* row_q8, const float* x, int64_t n);
float dot_q8_0_q8_0_avx2(const uint8_t* row_q8, const BlockQ8_0* x_q8, int64_t n);

float dot_q4_0_f32_scalar(const uint8_t* row_q4, const float* x, int64_t n);
float dot_q4_0_f32_avx2(const uint8_t* row_q4, const float* x, int64_t n);
float dot_q4_0_q8_0_avx2(const uint8_t* row_q4, const BlockQ8_0* x_q8, int64_t n);

// Splits [0, n) into contiguous chunks, one per thread, and joins.
// Contiguous ranges keep each thread's writes on its own cache lines.
class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return parts_; }
    void run(int64_t n, const std::function<void(int64_t, int64_t)>& fn);

private:
    struct State;
    State* s_;
    int parts_;
};

// Process-wide pool used by matvec_* (0/1 threads => none).
void set_threads(int n_threads);
int threads();
ThreadPool* pool();

}  // namespace zen
