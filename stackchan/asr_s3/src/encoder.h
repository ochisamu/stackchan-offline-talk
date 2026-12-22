// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"
#include "nn_ops.h"

#include <string>
#include <vector>

namespace chibi_asr {
namespace detail {

struct EncoderLayerCache {
    // Causal depthwise conv1d history: last (kernel-1) frames of GLU output [kernel-1, d]
    std::vector<float> conv_hist;
    int conv_len = 0;

    // Attention sliding KV cache (post-RoPE K, V): up to left*chunk frames
    // Stored per-head: [max_kv, d] fp32 (small: 64*256*4 = 64 KB/layer -> 12*2*64KB = 1.5 MB, or int8 384 KB)
    std::vector<int8_t> k_q;    // [max_kv, d]
    std::vector<float>  k_s;    // [max_kv, heads]
    std::vector<int8_t> v_q;    // [max_kv, d]
    std::vector<float>  v_s;    // [max_kv, heads]
    int kv_len = 0;
};

struct EncoderStreamCache {
    int total_frames = 0;
    std::vector<EncoderLayerCache> layers;

    void init(const Config &cfg);
};

struct ConvCache {
    // Only complete Conv2 input patches and their unscaled integer dots.
    // Data lives for one utterance. Measurements and the final gain are
    // never taken from a speculative prefix.
    static constexpr int frames=48, bins=19, width=1152, channels=128;
    AlignedBuf<int8_t> patches{frames*bins*width};
    AlignedBuf<int32_t> dots{frames*bins*channels};
    AlignedBuf<int32_t> sums{frames*bins};
    int start=-1, next=-1, reused=0;
    int64_t elapsed=0;
    bool full() const { return start>=0 && next-start>=frames; }
};
void preview_conv2(const int8_t *x, int rows, const uint8_t *w, int32_t *dots);
// When out is null, only populate the cache up to the last full window.
int run_subsample_tiled(const Recognizer &rec, const float *mel, int T_mel, float *out,
                        ConvCache *cache=nullptr);

// Full or chunk-masked Conformer Encoder: x[T, d] in-place (applies 12 blocks + final norm)
void run_conformer_encoder(const Recognizer &rec, float *x, int T, int chunk, int left);

// Blocks shared by the full encoder (encoder.cpp) and the streaming one (encoder_stream.cpp)
void window_sdpa(const int8_t *q, const float *qs, int nq, const int8_t *k, const float *ks, const int8_t *v,
                 const float *vs, int nk, int d, int heads, int h0, int h1, float *ctx);
void rope_quant_qkv(float *qkv, int T, int d, int heads, int pos0, const HalfRotaryTable &rot,
                    int8_t *q_q, float *q_s, int8_t *k_q, float *k_s, int8_t *v_q, float *v_s);
void conformer_ff(const Recognizer &rec, const std::string &pref, const float *x, float *out_add, int T,
                  float scale_mul);
// hist/hist_len: the streaming conv history, or null for the full encoder's zero left padding
void conformer_conv(const Recognizer &rec, const std::string &pref, const float *x, float *out_add, int T,
                    std::vector<float> *hist, int *hist_len);

// Incremental single-chunk streaming Conformer Encoder: x_chunk[T_chunk, d] in-place
void run_conformer_encoder_chunk(const Recognizer &rec, float *x_chunk, int T_chunk, EncoderStreamCache &cache);

}  // namespace detail
}  // namespace chibi_asr
