// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"
#include "repeated_edges.h"
#include "s3_tile.h"
#include <stdexcept>
#if defined(ASR6_DISTILL_TRACE) && !defined(ESP_PLATFORM)
#include <cstdio>
#endif
#ifdef ESP_PLATFORM
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
extern "C" void asr_dw256(float *,const float *,const float *,int);
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#if defined(ESP_PLATFORM) || defined(__EMSCRIPTEN__)
static bool (*call_probe)(int,const float *,int,int)=nullptr;
extern "C" void asr_call_probe(bool (*fn)(int,const float *,int,int)){call_probe=fn;}
#endif
namespace chibi_asr {
namespace detail {

// Scaled dot-product attention of nq queries over nk keys for heads [h0, h1). q/k/v are int8 [rows, d] with fp32
// scales [rows, heads]. The chunk-masked full encoder and the incremental streaming encoder both go through this
// one routine, so streaming chunk by chunk gives exactly the batch result.
void window_sdpa(const int8_t *q, const float *qs, int nq,
                 const int8_t *k, const float *ks, const int8_t *v, const float *vs, int nk,
                 int d, int heads, int h0, int h1, float *ctx, int8_t *keys) {
    const int dh = d / heads;
    const float inv_sqrt_d = 1.0f / std::sqrt((float)dh);
    const auto &elut = exp_neg_lut();
    // Gather one head only once. The S3 kernel sums exactly 64 int8 pairs.
    // Keep softmax and value accumulation in their original float order.
    constexpr int cap=320;
    alignas(16) float scores[cap], key_scale[cap], value_scale[cap];
    alignas(16) int32_t dots[cap];
    alignas(16) int8_t query[64];
#ifdef ESP_PLATFORM
    const auto score_dot=s3_dot64;
#else
    const auto score_dot=chibi_dot8_tile;
#endif
    int8_t *values=keys+nk*dh;
    for (int h = h0; h < h1; h++) {
        const int off = h * dh;
        for (int j=0; j<nk; ++j) {
            std::memcpy(keys+j*dh,k+j*d+off,dh);
            std::memcpy(values+j*dh,v+j*d+off,dh);
            key_scale[j]=ks[j*heads+h];
            value_scale[j]=vs[j*heads+h];
        }
        for (int t = 0; t < nq; t++) {
            std::memcpy(query,q+t*d+off,dh);
            const float qsc = qs[t*heads+h]*inv_sqrt_d;
            score_dot(query,keys,dh,nk,dots);
            float max_sc = -1e30f;
            for (int j = 0; j < nk; j++) {
                float sc = float(dots[j]) * (qsc * key_scale[j]);
                scores[j] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < nk; j++) {
                float e = elut(scores[j] - max_sc);
                scores[j] = e;
                sum_e += e;
            }
            const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float *dst = ctx + (size_t)t * d + off;
            std::memset(dst, 0, (size_t)dh * sizeof(float));
            for (int j = 0; j < nk; j++) {
                const int8_t *vp = values+j*dh;
                const float w = scores[j] * inv_s * value_scale[j];
                for (int i = 0; i < dh; i += 4) {
                    dst[i + 0] += w * (float)vp[i + 0];
                    dst[i + 1] += w * (float)vp[i + 1];
                    dst[i + 2] += w * (float)vp[i + 2];
                    dst[i + 3] += w * (float)vp[i + 3];
                }
            }
        }
    }
}

// RoPE on q and k of every head, then int8 per (row, head) for q, k and v: qkv [T, 3d] rows at positions pos0..
void rope_quant_qkv(float *qkv, int T, int d, int heads, int pos0, const HalfRotaryTable &rot,
                    int8_t *q_q, float *q_s, int8_t *k_q, float *k_s, int8_t *v_q, float *v_s) {
    const int dh = d / heads;
    const int half = rot.half;
    for (int t = 0; t < T; t++) {
        float *row = qkv + (size_t)t * 3 * d;
        const float *ct = rot.cos_tab.data() + (size_t)(pos0 + t - rot.start) * half;
        const float *st = rot.sin_tab.data() + (size_t)(pos0 + t - rot.start) * half;
        for (int h = 0; h < heads; h++) {
            const int off = h * dh;
            apply_half_rope(row + off, half, ct, st);
            apply_half_rope(row + d + off, half, ct, st);
            q_s[(size_t)t * heads + h] = quantize_row_s8(row + off, dh, dh, q_q + (size_t)t * d + off);
            k_s[(size_t)t * heads + h] = quantize_row_s8(row + d + off, dh, dh, k_q + (size_t)t * d + off);
            v_s[(size_t)t * heads + h] = quantize_row_s8(row + 2 * d + off, dh, dh, v_q + (size_t)t * d + off);
        }
    }
}

namespace {

// Chunk-masked self-attention over the whole sequence: chunk c sees chunks c-left..c (all past when left is 0).
void masked_attention(float *qkv, int T, int d, int heads, int chunk, int left, const HalfRotaryTable &rot,
                      float *ctx, EncoderLayerCache *history) {
    EncoderLayerCache local;
    auto &kv = history ? *history : local;
    if (!history) {
        kv.k_q.reset(T*d);
        kv.v_q.reset(T*d);
        kv.k_s.reset(T*heads);
        kv.v_s.reset(T*heads);
    }
    int base = kv.kv_len;
    AlignedBuf<int8_t> q_q(T*d);
    AlignedBuf<float> q_s(T*heads);
    rope_quant_qkv(qkv, T, d, heads, base, rot, q_q.data(), q_s.data(),
                   kv.k_q.data()+base*d, kv.k_s.data()+base*heads,
                   kv.v_q.data()+base*d, kv.v_s.data()+base*heads);
    kv.kv_len += T;
    if (base+T > 320 || d/heads != 64) throw std::invalid_argument("streaming attention shape");
    AlignedBuf<int8_t> scratch0((base+T)*128,true), scratch1((base+T)*128,true);
    auto run = [&](int h0, int h1, int8_t *keys) {
        for (int c0 = 0; c0 < T; c0 += chunk) {
            const int nq = std::min(chunk, T - c0);
            const int lo = left > 0 ? std::max(0, base + c0 - left * chunk) : 0;
            const int hi = base + c0 + nq;
            window_sdpa(q_q.data() + (size_t)c0 * d, q_s.data() + (size_t)c0 * heads, nq,
                        kv.k_q.data() + (size_t)lo * d, kv.k_s.data() + (size_t)lo * heads,
                        kv.v_q.data() + (size_t)lo * d, kv.v_s.data() + (size_t)lo * heads, hi - lo,
                        d, heads, h0, h1, ctx + (size_t)c0 * d, keys);
        }
    };
    parallel_pair([&]() { run(0, heads / 2, scratch0.data()); }, [&]() { run(heads / 2, heads, scratch1.data()); });
}

// Self-attention with Half-split RoPE, optional chunk/left mask, and S3 int8 SDPA
// Normalization and Q4 projection are independent across time. Consume
// each group before the next one so quantized rows stay in internal RAM.
// Do not split the attention itself, which still sees the entire sequence.
void normalized_projection(const Recognizer &rec, const std::string &pref,
                           const char *layer, const float *x, int frames, float *dst, int width) {
    const int d=rec.config().d;
    const int span=std::min(96,frames);
    AlignedBuf<int8_t> q(size_t(span)*d,true);
    AlignedBuf<float> scales(span);
    const float *w=rec.tensor(pref+".norm.weight").f32();
    const float *b=rec.tensor(pref+".norm.bias").f32();
    const auto &matrix=rec.tensor(pref+layer+".weight");
    const float *bias=rec.tensor(pref+layer+".bias").f32();
    for (int i=0; i<frames; i+=span) {
        const int n=std::min(span,frames-i);
        layer_norm_quant_sym(x+i*d,n,d,w,b,rec.config().norm_eps,q.data(),scales.data());
        matmul_packed(q.data(),scales.data(),nullptr,n,matrix,bias,dst+i*width,width,
                      rec.staging(),rec.staging_bytes());
    }
}

void conformer_self_attention(const Recognizer &rec, const std::string &pref,
                              const float *x, float *out_add, int T,
                              int chunk, int left, const HalfRotaryTable &rot,
                              const RepeatedEdges &edges, EncoderLayerCache *history,
                              const FrontendRows *prefix) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int heads = cfg.heads;
    const int dh = d / heads;  // 64
    const float inv_sqrt_d = 1.0f / std::sqrt((float)dh);

    const int skip = prefix ? prefix->count : 0;
    AlignedBuf<float> qkv(size_t(T-skip)*3*d);
    normalized_projection(rec,pref,".qkv",x+size_t(skip+edges.first)*d,edges.size(),
                          qkv.data()+size_t(edges.first)*3*d,3*d);
    edges.restore(qkv.data(), 3*d);
    // The short recheck fits up to 76 KiB of context in a contiguous
    // internal block. Longer turns leave this space for the head buffers.
    AlignedBuf<float> ctx((size_t)T * d,T<=76);
    if (chunk > 0) {
        masked_attention(qkv.data(), T, d, heads, chunk, left, rot, ctx.data(), history);
        linear_quant(ctx.data(), T, rec.tensor(pref + ".out.weight"), rec.tensor(pref + ".out.bias").f32(),
                     out_add, rec.staging(), rec.staging_bytes(), false, true, 1.0f);
        return;
    }
    // S3 dot8 reduces contiguous rows. Keep one row per key and one
    // per value channel. Only the latter needs zero extension to 32 bytes.
    // Allocate both workspaces on the caller so allocation failures unwind
    // on that task, never inside the persistent second-core worker.
    constexpr int max_t = 320;
    if (dh != 64 || T > max_t) throw std::invalid_argument("K151 attention shape");
    const int stride = (T + 31) & ~31;
    const size_t kv_bytes = (size_t)(T + stride) * dh;
    AlignedBuf<int8_t> kv0(kv_bytes, true), kv1(kv_bytes, true);
#ifdef ESP_PLATFORM
    const auto score_dot = s3_dot64;
#else
    const auto score_dot = chibi_dot8_tile;
#endif
    auto run_heads = [&](int h0, int h1, int8_t *keys) {
        const float *etab = exp_neg_lut().tab;
        int8_t *values = keys + T * dh;
        alignas(16) float ks[max_t], vs[max_t], scores[max_t], tmp[64];
        alignas(16) int32_t dots[max_t], ctx_q[64];
        alignas(16) int8_t input[64], weights[max_t]{};
        std::memset(values, 0, (size_t)stride * dh);
        for (int h = h0; h < h1; ++h) {
            const float *head = qkv.data() + h*dh;
            auto rotate = [&](const float *src, int t, int8_t *dst) {
                std::memcpy(tmp,src,dh*sizeof(float));
                apply_half_rope(tmp,rot.half,rot.cos_tab.data()+t*rot.half,
                                rot.sin_tab.data()+t*rot.half);
                return quantize_row_s8(tmp,dh,dh,dst);
            };
            for (int t = 0; t < skip; ++t) {
                const auto &a = prefix->attention;
                ks[t]=a.ks[t*heads+h];
                vs[t]=a.vs[t*heads+h];
                const int off=t*d+h*dh;
                std::memcpy(keys+t*dh,a.k.data()+off,dh);
                for (int i=0; i<dh; ++i) values[i*stride+t]=a.v[off+i];
            }
            for (int t = skip; t < T; ++t) {
                const float *row = head + (t-skip)*3*d;
                ks[t] = rotate(row+d,t,keys+t*dh);
                vs[t] = quantize_row_s8(row+2*d,dh,dh,input);
                for (int i=0; i<dh; ++i) values[i*stride+t]=input[i];
            }
            for (int t = 0; t < T; ++t) {
                const bool ready = t < skip;
                const float qs = (ready ? prefix->attention.qs[t*heads+h] :
                                  rotate(head+(t-skip)*3*d,t,input)) * inv_sqrt_d;
                const int8_t *query = ready ? prefix->attention.q.data()+t*d+h*dh : input;
                score_dot(query,keys,dh,T,dots);
                float mx = -1e30f;
                for (int k=0; k<T; ++k) {
                    float sc = (float)dots[k] * (qs * ks[k]);
                    scores[k] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.f, peak = 0.f;
                for (int k=0; k<T; ++k) {
                    float dx = scores[k]-mx;
                    float e = dx <= ExpNegLut::XMIN ? 0.f :
                        etab[(int)((dx-ExpNegLut::XMIN)*ExpNegLut::INV_STEP + .5f)];
                    sum += e;
                    scores[k] = e*vs[k];
                    if (scores[k] > peak) peak = scores[k];
                }
                float *dst = ctx.data() + t*d + h*dh;
                if (peak <= 0.f || sum <= 0.f) {
                    std::fill_n(dst,dh,0.f);
                    continue;
                }
                float inv = 127.f/peak;
                for (int k=0; k<T; ++k)
                    weights[k] = (int8_t)std::min(127,(int)(scores[k]*inv+.5f));
                const float scale = peak/(127.f*sum);
                chibi_dot8_tile(weights,values,stride,dh,ctx_q);
                for (int i=0; i<dh; ++i) dst[i] = (float)ctx_q[i]*scale;
            }
        }
    };
    parallel_pair([&]() { run_heads(0, heads/2, kv0.data()); },
                  [&]() { run_heads(heads/2, heads, kv1.data()); });
    kv0.reset(0);
    kv1.reset(0);

    linear_quant(ctx.data(), T, rec.tensor(pref + ".out.weight"), rec.tensor(pref + ".out.bias").f32(),
                 out_add, rec.staging(), rec.staging_bytes(), false, true, 1.0f);
}

}  // namespace

void conformer_ff(const Recognizer &rec, const std::string &pref,
                  const float *x, float *out_add, int T, float scale_mul) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int ff = cfg.ff;

    // Feed-forward blocks do not mix frames. Finish a stripe through
    // both projections while its 1024-wide activation still fits in SRAM.
    // Allow a slightly wider stripe if it saves an entire weight pass.
    // Otherwise keep the 48-row working set for the common two-pass case.
#ifdef K151_FULL_Q3
    // One pass over the packed weights for most short turns.
    constexpr int single_pass = 68;
#else
    constexpr int single_pass = 56;
#endif
    const int stripe=T<=single_pass ? T : (T>96 && T<=112 ? (T+1)/2 : 48);
    AlignedBuf<int8_t> h_q((size_t)stripe * ff,true);
    AlignedBuf<float> h_s(stripe), h_m(stripe);
    AlignedBuf<int8_t> ln_q(size_t(stripe)*d,true);
    AlignedBuf<float> ln_s(stripe);
    const float *norm_w=rec.tensor(pref+".norm.weight").f32();
    const float *norm_b=rec.tensor(pref+".norm.bias").f32();
    const auto &up=rec.tensor(pref + ".up.weight");
    const auto &down=rec.tensor(pref + ".down.weight");
    const auto *up_bias=rec.tensor(pref + ".up.bias").f32();
    const auto *down_bias=rec.tensor(pref + ".down.bias").f32();
    for (int at=0; at<T; at+=stripe) {
        const int cnt=std::min(stripe,T-at);
        layer_norm_quant_sym(x+at*d,cnt,d,norm_w,norm_b,cfg.norm_eps,ln_q.data(),ln_s.data());
        matmul_fused_act_quant(ln_q.data(), ln_s.data(), nullptr, cnt,
                               up, up_bias, ACT_SILU, h_q.data(), h_s.data(), h_m.data(),
                               rec.staging(), rec.staging_bytes());
        matmul_packed(h_q.data(), h_s.data(), h_m.data(), cnt,
                      down, down_bias, out_add+at*d, d, rec.staging(), rec.staging_bytes(),
                      0, -1, true, scale_mul);
    }
}

void conformer_conv(const Recognizer &rec, const std::string &pref,
                    const float *x, float *out_add, int T,
                    std::vector<float> *hist, int *hist_len) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int K = cfg.kernel;  // 15
    const int pad = K - 1;     // 14

    AlignedBuf<float> up_out(size_t(T)*2*d);
    normalized_projection(rec,pref,".up",x,T,up_out.data(),2*d);

    // GLU(up_out): a * sigmoid(b) -> [T, d]
    // Up to 15 successive depthwise windows read each GLU row.
    AlignedBuf<float> glu((size_t)T * d,T<=76);
    const auto &sig = sigmoid_lut();
    parallel_for_chunks(T, balanced_chunk(T, 32), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            const float *u = up_out.data() + (size_t)t * 2 * d;
            float *g = glu.data() + (size_t)t * d;
            for (int c = 0; c < d; c++) {
                g[c] = u[c] * sig(u[d + c]);
            }
        }
    });

    // Causal Depthwise Conv1d (kernel=15, left-padded by 14 or streaming history)
    const float *dw_w = rec.tensor(pref + ".depthwise.weight").f32();  // [d, K]
    const float *dw_b = rec.tensor(pref + ".depthwise.bias").f32();    // [d]
    const float *ln2_w = rec.tensor(pref + ".norm2.weight").f32();
    const float *ln2_b = rec.tensor(pref + ".norm2.bias").f32();
    const auto &silu = silu_lut();

    // Transpose dw_w [d, K] -> w_kc [K, d] on stack/SRAM for vectorizable channel loop
    AlignedBuf<float> w_kc_buf((size_t)K * d, true);
    float *w_kc = w_kc_buf.data();
    for (int c = 0; c < d; c++) {
        for (int k = 0; k < K; k++) w_kc[k * d + c] = dw_w[c * K + k];
    }

    const int h_cnt = (hist && hist_len) ? *hist_len : 0;
    const float *h_ptr = (hist && h_cnt > 0) ? hist->data() : nullptr;

    AlignedBuf<int8_t> dw_q((size_t)T * d);
    AlignedBuf<float>  dw_s((size_t)T);
    AlignedBuf<float>  dw_m((size_t)T);

    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) float acc[256];
        alignas(16) float nrm[256];
        alignas(16) int8_t qs[256];
        for (int t = t0; t < t1; t++) {
            std::memcpy(acc, dw_b, (size_t)d * sizeof(float));
#ifdef ESP_PLATFORM
            if (d == 256 && (!h_cnt || !(uintptr_t(h_ptr)&15))) {
                // Preserve the tap order across the streaming boundary.
                const int past = std::min(h_cnt, std::max(0,pad-t));
                if (past) asr_dw256(acc,h_ptr+(h_cnt-past)*d,w_kc+(pad-t-past)*d,past);
                const int taps=std::min(t+1,K);
                asr_dw256(acc,glu.data()+(t+1-taps)*d,w_kc+(K-taps)*d,taps);
            } else
#endif
            for (int k = 0; k < K; k++) {
                int s = t - pad + k;
                const float *src = nullptr;
                if (s >= 0) {
                    src = glu.data() + (size_t)s * d;
                } else if (h_ptr && (s + h_cnt) >= 0) {
                    src = h_ptr + (size_t)(s + h_cnt) * d;
                } else {
                    continue;
                }
                const float *wp = w_kc + k * d;
                for (int c = 0; c < d; c += 4) {
                    acc[c + 0] += src[c + 0] * wp[c + 0];
                    acc[c + 1] += src[c + 1] * wp[c + 1];
                    acc[c + 2] += src[c + 2] * wp[c + 2];
                    acc[c + 3] += src[c + 3] * wp[c + 3];
                }
            }
            layer_norm_vec(acc, nrm, d, ln2_w, ln2_b, cfg.norm_eps);
            for (int c = 0; c < d; c++) nrm[c] = silu(nrm[c]);
            dw_s[t] = quantize_row_asym_s8(nrm, d, d, qs, &dw_m[t]);
            std::memcpy(dw_q.data() + (size_t)t * d, qs, (size_t)d);
        }
    });

    // Update streaming conv history (last `pad` frames of glu)
    if (hist && hist_len) {
        if (T >= pad) {
            std::memcpy(hist->data(), glu.data() + (size_t)(T - pad) * d, (size_t)pad * d * sizeof(float));
            *hist_len = pad;
        } else {
            int keep = std::min(h_cnt, pad - T);
            if (keep > 0) {
                std::memmove(hist->data(), hist->data() + (size_t)(h_cnt - keep) * d, (size_t)keep * d * sizeof(float));
            }
            std::memcpy(hist->data() + (size_t)keep * d, glu.data(), (size_t)T * d * sizeof(float));
            *hist_len = keep + T;
        }
    }

    matmul_packed(dw_q.data(), dw_s.data(), dw_m.data(), T,
                  rec.tensor(pref + ".down.weight"), rec.tensor(pref + ".down.bias").f32(),
                  out_add, d, rec.staging(), rec.staging_bytes(), 0, -1, true, 1.0f);
}

// Only Q/K/V and their absolute positions are stable. Attention scores
// and normalization still see every key, including the final right pad.
void preview_attention(const Recognizer &rec, FrontendRows &front, int count) {
    const auto &cfg=rec.config();
    const int at=front.count, d=cfg.d, h=cfg.heads;
    AlignedBuf<float> qkv(size_t(count)*3*d);
    normalized_projection(rec,"blocks.0.attn",".qkv",front.data.data()+at*d,
                          count,qkv.data(),3*d);
    HalfRotaryTable rot(count,d/h,cfg.rope_base,at);
    auto &a=front.attention;
    rope_quant_qkv(qkv.data(),count,d,h,at,rot,
                   a.q.data()+at*d,a.qs.data()+at*h,a.k.data()+at*d,
                   a.ks.data()+at*h,a.v.data()+at*d,a.vs.data()+at*h);
}

EncoderStreamCache::EncoderStreamCache(const Config &cfg)
    : layers(cfg.encoder_layers), encoded(capacity*cfg.d), pcm(capacity*cfg.hop*4) {
    for (auto &layer : layers) {
        layer.k_q.reset(capacity*cfg.d);
        layer.v_q.reset(capacity*cfg.d);
        layer.k_s.reset(capacity*cfg.heads);
        layer.v_s.reset(capacity*cfg.heads);
        // Keep the allocation above the internal-RAM preference threshold.
        layer.conv_hist.reserve(4097);
        layer.conv_hist.resize(2*(cfg.kernel-1)*cfg.d);
    }
}

// A late gain ramp can change the last chunk without changing the
// preceding context. Keep only complete chunks with byte-identical input,
// including every sample of the last seven-mel convolution window.
bool EncoderStreamCache::retain(const float *samples, int n, const Config &cfg) {
    auto matches = [&](int k) {
        return k >= 0 && k <= n && !std::memcmp(samples, pcm.data(), size_t(k)*sizeof(float));
    };
    if (matches(pcm_count)) return true;
    const int pad = int(std::lround(cfg.pad*cfg.sample_rate));
    auto need = [&](int t) { return (4*t+2)*cfg.hop+cfg.window-pad; };
    if (!total_frames || !matches(need(total_frames))) {
        if (!checkpoint || !matches(need(checkpoint))) return false;
        total_frames = checkpoint;
        checkpoint = 0;
        for (auto &layer : layers) {
            // K/V rows and encoded outputs are append-only. Only the
            // causal convolution needs its previous rolling history.
            layer.kv_len = total_frames;
            layer.conv_len = std::min(total_frames,cfg.kernel-1);
            const int stride = (cfg.kernel-1)*cfg.d;
            auto *h = layer.conv_hist.data();
            std::memcpy(h,h+stride,stride*sizeof(float));
        }
    }
    prepared = total_frames;
    front.count = std::min(front.count,prepared);
    pcm_count = need(prepared);
    return true;
}

void run_conformer_encoder(const Recognizer &rec, float *x, int T, int chunk, int left,
                           EncoderStreamCache *state, FrontendRows *prefix) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int dh = d / cfg.heads;
    const int length = T + (state ? state->total_frames : 0);
    if (state && (chunk <= 0 || state->total_frames % chunk || length > EncoderStreamCache::capacity))
        throw std::invalid_argument("invalid streaming boundary");
    const bool cached = dh == 64 && cfg.rope_base == 10000.f && length <= k151_rotary().len;
    HalfRotaryTable extended;
    if (!cached) extended = HalfRotaryTable(length, dh, cfg.rope_base);
    const HalfRotaryTable &rot = cached ? k151_rotary() : extended;

#if defined(K151_DEEP_ASR) || !defined(ESP_PLATFORM)
    // On short utterances the intermediate kana representation sometimes
    // retains syllables lost by the distilled tail. Save it in this pass.
    AlignedBuf<float> middle;
    if (cfg.encoder_layers == 9 && T <= 110) middle.reset(size_t(T)*d);
#endif
    for (int l = 0; l < cfg.encoder_layers; l++) {
#ifdef ESP_PLATFORM
        vTaskDelay(1);
#endif
        rec.check_cancel();
#if defined(ASR6_DISTILL_TRACE) && !defined(ESP_PLATFORM)
        // A training record contains T followed by six block inputs and the normalized output.
        if ((!l && std::fwrite(&T, sizeof(T), 1, stdout) != 1) ||
            std::fwrite(x, sizeof(float), T*d, stdout) != size_t(T*d))
            throw std::runtime_error("failed to write teacher features");
#endif
        const std::string p = "blocks." + std::to_string(l);
        // The first FF and QKV projection depend only on the current row.
        // After RoPE, equal padding rows need distinct attention contexts.
        const int skip = l == 0 && prefix ? prefix->count : 0;
        float *tail = x + size_t(skip)*d;
        const auto rows = l == 0 ? RepeatedEdges(T-skip,tail,d,d) : RepeatedEdges(T);
        float *active = tail + size_t(rows.first)*d;
        if (rows.size()) conformer_ff(rec, p + ".ff1", active, active, rows.size(), 0.5f);
        rows.restore(tail,d);
        auto *history = state ? &state->layers[l] : nullptr;
        conformer_self_attention(rec, p + ".attn", x, x, T, chunk, left, rot, rows, history, skip ? prefix : nullptr);
        // Speech can resume after the first attention pass. Keep the
        // input rows and QKV through the second block's attention so a
        // cancelled decode can restore the original PCM-guarded prefix.
        // Longer inputs need that memory for the next full QKV allocation.
        if (prefix && l == (T <= 200 ? 1 : 0)) {
            rec.check_cancel();
            *prefix = {};
        }
#ifdef ASR6_TEST_ENCODER
        // Exercise the same cancellation point as a mid-sentence pause.
        extern bool cancel_after_attention;
        if (skip && cancel_after_attention) {
            cancel_after_attention=false;
            throw Cancelled();
        }
#endif
        conformer_conv(rec, p + ".conv", x, x, T, history ? &history->conv_hist : nullptr,
                       history ? &history->conv_len : nullptr);
        conformer_ff(rec, p + ".ff2", x, x, T, 0.5f);
#if defined(ESP_PLATFORM) || defined(__EMSCRIPTEN__)
        if(call_probe && cfg.encoder_layers==12 && (l==2 || l==3 || l==5) &&
            call_probe(l+1,x,T,d))throw Cancelled();
#endif
#if defined(K151_DEEP_ASR) || !defined(ESP_PLATFORM)
        if (l == 5 && middle.data())
            layer_norm(x, middle.data(), T, d, rec.tensor("norm.weight").f32(),
                       rec.tensor("norm.bias").f32(), cfg.norm_eps);
#endif
    }
    if (state) state->total_frames = length;
    layer_norm(x, x, T, d, rec.tensor("norm.weight").f32(), rec.tensor("norm.bias").f32(), cfg.norm_eps);
#if defined(K151_DEEP_ASR) || !defined(ESP_PLATFORM)
    // The shared CTC projection is affine, so blend before it to avoid
    // allocating a second score matrix or running another decoder.
    if (middle.data()) {
        for (int j=0; j<T*d; ++j) x[j] += .32f * (middle.data()[j] - x[j]);
    }
#endif
#if defined(ASR6_DISTILL_TRACE) && !defined(ESP_PLATFORM)
    if (std::fwrite(x, sizeof(float), T*d, stdout) != size_t(T*d))
        throw std::runtime_error("failed to write teacher output");
#endif
}
}  // namespace detail
}  // namespace chibi_asr
