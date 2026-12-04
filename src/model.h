// zeninfer - model.h : Qwen2 forward pass with native mmap-backed Q8_0/Q4_0 weights & Prefix KV cache.
//
// Layout note: ggml stores a matrix with dims = [ne0, ne1] where ne0 varies
// fastest, so a weight of shape [n_in, n_out] is already row-major [n_out][n_in]
// once flattened -- exactly the layout a row-per-output matvec wants.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gguf.h"

namespace zen {

enum class WeightsMode { Native, F32 };

const char* weights_mode_name(WeightsMode mode);
void set_weights_mode(WeightsMode mode);
WeightsMode weights_mode();

struct Mat {
    int64_t n_in = 0;                // columns
    int64_t n_out = 0;               // rows
    DType dtype = DType::F32;        // actual storage dtype
    int64_t row_bytes = 0;           // byte stride per row when quantized
    const uint8_t* qdata = nullptr;  // non-owning mmap pointer into GGUFFile
    std::vector<float> w;            // populated only when dtype == DType::F32

    bool is_quantized() const { return qdata != nullptr && dtype != DType::F32; }
    const uint8_t* qrow(int64_t r) const { return qdata + r * row_bytes; }
    const float* row(int64_t r) const { return w.data() + r * n_in; }

    void extract_row_f32(int64_t r, float* dst) const {
        if (is_quantized()) {
            dequantize(dtype, qrow(r), dst, n_in);
        } else {
            std::memcpy(dst, row(r), static_cast<size_t>(n_in) * sizeof(float));
        }
    }
};

struct Vec {
    std::vector<float> v;

    const float* data() const { return v.data(); }
    float* data() { return v.data(); }
    int64_t size() const { return static_cast<int64_t>(v.size()); }
};

struct Layer {
    Mat wq, wk, wv, wo;        // attention projections
    Mat w_gate, w_up, w_down;  // SwiGLU FFN
    Vec bq, bk, bv;            // Qwen2 keeps Q/K/V biases
    Vec attn_norm, ffn_norm;
};

struct Config {
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int n_ctx = 0;
    float rms_eps = 1e-6f;
    float rope_base = 10000.0f;
    int head_dim = 0;   // n_embd / n_head
    int n_vocab = 0;

    int n_group() const { return n_head / n_head_kv; }  // query heads per kv head
};

// Key/value cache: one contiguous buffer per side, indexed [layer][pos][kv_dim].
struct KVCache {
    int n_layer = 0;
    int n_ctx = 0;
    int kv_dim = 0;
    int64_t len = 0;  // positions written so far
    std::vector<float> k;
    std::vector<float> v;

    void reset(int layers, int ctx, int dim);
    void clear() { len = 0; }
    float* k_at(int layer, int64_t pos);
    float* v_at(int layer, int64_t pos);
    const float* k_at(int layer, int64_t pos) const;
    const float* v_at(int layer, int64_t pos) const;
    uint64_t bytes() const {
        return (k.size() + v.size()) * sizeof(float);
    }
};

class Model {
  public:
    // GGUFFile `f` MUST outlive Model when WeightsMode::Native is active (mmap-backed pointers).
    explicit Model(const GGUFFile& f, WeightsMode mode = weights_mode());

    const Config& cfg() const { return cfg_; }
    const std::string& arch() const { return arch_; }
    WeightsMode mode() const { return mode_; }

    // Heap bytes allocated for f32 weights (biases/norms + any f32 fallback matrices).
    uint64_t heap_weight_bytes() const { return heap_weight_bytes_; }
    // Zero-copy mmap bytes referenced directly for quantized matrices.
    uint64_t mmap_weight_bytes() const { return mmap_weight_bytes_; }
    // Total weight footprint in RAM (heap + mmap).
    uint64_t resident_bytes() const { return heap_weight_bytes_ + mmap_weight_bytes_; }
    // Total bytes streamed per single-token decode (excludes embedding lookup table).
    uint64_t effective_weight_bytes() const { return effective_weight_bytes_; }
    uint64_t source_bytes() const { return source_bytes_; }

    // Reference path, no cache: returns logits of the LAST token, n_vocab floats.
    std::vector<float> forward(const std::vector<int32_t>& tokens);
    // Logits for every position, row-major [n_tokens][n_vocab].
    std::vector<float> forward_all(const std::vector<int32_t>& tokens);

    // ---- incremental path (M3 + M6 Prefix KV Cache) ----------------------
    void reserve_cache(int n_ctx);
    void reset_cache() {
        cache_.clear();
        cached_tokens_.clear();
    }
    int64_t cache_len() const { return cache_.len; }
    uint64_t cache_bytes() const { return cache_.bytes(); }
    // Appends `tokens` at cache_len and returns the logits of the last one.
    const std::vector<float>& eval(const std::vector<int32_t>& tokens);
    // Evaluates `prompt`, optionally reusing Longest Common Prefix (LCP) from existing KV cache.
    const std::vector<float>& eval_with_prefix_cache(
        const std::vector<int32_t>& prompt,
        bool enable_prefix_cache,
        int64_t* out_cached_tokens = nullptr);

  private:
    void load(const GGUFFile& f);
    Vec read_vec(const GGUFFile& f, const std::string& name);
    Mat read_mat(const GGUFFile& f, const std::string& name, int64_t n_in, int64_t n_out, bool counts_for_decode = true);

    Config cfg_;
    std::string arch_;
    WeightsMode mode_ = WeightsMode::Native;
    Mat token_embd_;  // [n_vocab][n_embd]
    Mat output_;      // [n_vocab][n_embd]
    Vec output_norm_;
    std::vector<Layer> layers_;
    KVCache cache_;
    std::vector<int32_t> cached_tokens_;
    std::vector<float> logits_;
    uint64_t heap_weight_bytes_ = 0;
    uint64_t mmap_weight_bytes_ = 0;
    uint64_t effective_weight_bytes_ = 0;
    uint64_t source_bytes_ = 0;
};

// ---------------------------------------------------------------- ops
void rmsnorm(float* out, const float* x, const float* w, int64_t n, float eps);
void matvec(float* y, const float* x, const Mat& m);
void rope_neox(float* x, int64_t n_head, int64_t head_dim, int64_t pos, float base);
void silu_inplace(float* x, int64_t n);

}  // namespace zen
