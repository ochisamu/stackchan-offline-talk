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

    // One slot per encoder frame, in absolute position order.
    AlignedBuf<int8_t> k_q, v_q;
    AlignedBuf<float> k_s, v_s;
    int kv_len = 0;
};

// Quantized per-head projections use the same scales as full attention.
// Only the first block has row-independent inputs on the full-context path.
struct PrefixAttention {
    AlignedBuf<int8_t> q, k, v;
    AlignedBuf<float> qs, ks, vs;
    void allocate(int n, const Config &cfg) {
        q.reset(n*cfg.d); k.reset(n*cfg.d); v.reset(n*cfg.d);
        qs.reset(n*cfg.heads); ks.reset(n*cfg.heads); vs.reset(n*cfg.heads);
    }
};
// For a short recheck these are shared convolution outputs. On a long
// turn the six-layer encoder has also applied its first FF and QKV.
struct FrontendRows {
    PrefixAttention attention;
    AlignedBuf<float> data;
    int count = 0;
    bool after_ff1 = false;
};

// The six-layer model uses bidirectional attention. Cache its first
// feed-forward residual and projections, before any position mixes with other rows.
struct TeacherPrefix {
    static constexpr int capacity = 288;
    FrontendRows front;
    AlignedBuf<float> pcm;
    int samples = 0, pad_samples = -1;
    TeacherPrefix() = default;
    explicit TeacherPrefix(const Config &cfg) : pcm(capacity*4*cfg.hop) {
        front.data.reset(size_t(capacity)*cfg.d);
        front.after_ff1 = true;
        front.attention.allocate(capacity,cfg);
    }
    // Before attention these rows are independent. Drop groups from
    // the tail until their entire PCM window matches again.
    bool retain(const float *x, int n, const Config &cfg) {
        while (front.count) {
            if (samples <= n && !std::memcmp(pcm.data(),x,size_t(samples)*sizeof(float)))
                return true;
            if (front.count <= 8) break;
            front.count -= 8;
            samples -= 8*4*cfg.hop;
            if (samples <= 0) break;
        }
        samples = front.count = 0;
        return false;
    }
};

struct EncoderStreamCache {
    FrontendRows front;
    // Bound speculative storage. Longer turns fall back to batch decoding.
    static constexpr int capacity = 160;
    // [0,total_frames) is encoded. The remaining prepared rows are
    // subsampled but have not advanced any attention or convolution state.
    int total_frames = 0;
    int prepared = 0;
    int checkpoint = 0;
    int pcm_count = 0;
    int64_t elapsed = 0;
    std::vector<EncoderLayerCache> layers;
    AlignedBuf<float> encoded, pcm;
    explicit EncoderStreamCache(const Config &cfg);
    bool retain(const float *samples, int n, const Config &cfg);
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
void run_conformer_encoder(const Recognizer &rec, float *x, int T, int chunk, int left,
                           EncoderStreamCache *state = nullptr, FrontendRows *prefix = nullptr);
void preview_attention(const Recognizer &rec, FrontendRows &front, int count);

// Blocks shared by the full encoder (encoder.cpp) and the streaming one (encoder_stream.cpp)
void window_sdpa(const int8_t *q, const float *qs, int nq, const int8_t *k, const float *ks, const int8_t *v,
                 const float *vs, int nk, int d, int heads, int h0, int h1, float *ctx, int8_t *keys);
void rope_quant_qkv(float *qkv, int T, int d, int heads, int pos0, const HalfRotaryTable &rot,
                    int8_t *q_q, float *q_s, int8_t *k_q, float *k_s, int8_t *v_q, float *v_s);
void conformer_ff(const Recognizer &rec, const std::string &pref, const float *x, float *out_add, int T,
                  float scale_mul);
// hist/hist_len: the streaming conv history, or null for the full encoder's zero left padding
void conformer_conv(const Recognizer &rec, const std::string &pref, const float *x, float *out_add, int T,
                    std::vector<float> *hist, int *hist_len);

}  // namespace detail
}  // namespace chibi_asr
