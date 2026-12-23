// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/kernels.h"
#include "chibi_asr/model_format.h"
#include "matmul_internal.h"
#include "s3_tile.h"
#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <array>
#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#endif

namespace chibi_asr {

using namespace detail;

namespace {

IRAM_ATTR void compute_xsum_groups(const int8_t * __restrict x_q, int T, int K_pad, int group_size,
                                   int32_t * __restrict xsum_grp) {
    const int n_groups = K_pad / group_size;
    for (int t = 0; t < T; t++) {
        const int8_t *xr = x_q + (size_t)t * K_pad;
        int32_t *dst = xsum_grp + (size_t)t * n_groups;
        for (int g = 0; g < n_groups; g++) {
            const int8_t *xg = xr + (size_t)g * group_size;
            int32_t s = 0;
            for (int j = 0; j < group_size; j += 4) {
                s += (int32_t)xg[j + 0] + (int32_t)xg[j + 1] + (int32_t)xg[j + 2] + (int32_t)xg[j + 3];
            }
            dst[g] = s;
        }
    }
}

IRAM_ATTR void compute_xsum_rows(const int8_t * __restrict x_q, const float * __restrict x_scale,
                                 int T, int K_pad, float * __restrict xm_eff) {
    // The offset correction is the exact dot product with a row of
    // signed ones. Reuse the S3 kernel (32-byte multiples, aligned rows).
    alignas(16) static constexpr auto ones = [] {
        std::array<int8_t,2432> row{};
        for (auto &v : row) v=1;
        return row;
    }();
    if (K_pad > 0 && !(K_pad % 32) && K_pad <= int(ones.size()) &&
        !(reinterpret_cast<uintptr_t>(x_q) & 15)) {
        alignas(16) int32_t sum[80];
        for (int at=0; at<T; at+=80) {
            int n=std::min(80,T-at);
            chibi_dot8_tile(ones.data(),x_q+(size_t)at*K_pad,K_pad,n,sum);
            for (int i=0; i<n; ++i) xm_eff[at+i]=x_scale[at+i]*(float)sum[i];
        }
        return;
    }
    for (int t = 0; t < T; t++) {
        const int8_t *xr = x_q + (size_t)t * K_pad;
        int32_t s = 0;
        for (int k = 0; k < K_pad; k += 4) {
            s += (int32_t)xr[k + 0] + (int32_t)xr[k + 1] + (int32_t)xr[k + 2] + (int32_t)xr[k + 3];
        }
        xm_eff[t] = x_scale[t] * (float)s;
    }
}

IRAM_ATTR void q4_accum_group(const int32_t * __restrict acc_mf, const float * __restrict sc, const float * __restrict mn,
                              const int32_t * __restrict xsum_grp, int n_groups, int g, int cnt,
                              float (* __restrict sum_blk)[16]) {
    for (int ti = 0; ti < cnt; ti++) {
        const int32_t *ap = acc_mf + (size_t)ti * 16;
        const float xg = (float)xsum_grp[(size_t)ti * n_groups + g];
        float *sp = sum_blk[ti];
        for (int o = 0; o < 16; o += 4) {
            sp[o + 0] += (float)ap[o + 0] * sc[o + 0] + xg * mn[o + 0];
            sp[o + 1] += (float)ap[o + 1] * sc[o + 1] + xg * mn[o + 1];
            sp[o + 2] += (float)ap[o + 2] * sc[o + 2] + xg * mn[o + 2];
            sp[o + 3] += (float)ap[o + 3] * sc[o + 3] + xg * mn[o + 3];
        }
    }
}

IRAM_ATTR void q4_grp_gemm_block(const int8_t * __restrict xq_t0, const uint8_t * __restrict w_blk,
                                 const uint16_t * __restrict sm_blk, const int32_t * __restrict xs_t0,
                                 int K_pad, int group_size, int n_groups, int cnt, bool use_pie,
                                 float (* __restrict sum_blk)[16]) {
    const int g_chunks = group_size / 16;
    const size_t grp_bytes = (size_t)group_size * 8;
    alignas(16) int32_t acc_mf[16 * 16];
    float sc[16], mn[16];
    std::memset(sum_blk, 0, (size_t)cnt * 16 * sizeof(float));

    for (int g = 0; g < n_groups; g++) {
        const uint16_t *sm_g = sm_blk + (size_t)g * 32;
        for (int o = 0; o < 16; o++) {
            sc[o] = fp16_to_f32(sm_g[o]);
            mn[o] = fp16_to_f32(sm_g[16 + o]);
        }
        if (use_pie) pie_gemm_q4_grp_mf(xq_t0 + (size_t)g * group_size, w_blk + (size_t)g * grp_bytes, K_pad, g_chunks, cnt, acc_mf);
        else gemm_q4_grp_mf_c(xq_t0 + (size_t)g * group_size, w_blk + (size_t)g * grp_bytes, K_pad, g_chunks, cnt, acc_mf);
        q4_accum_group(acc_mf, sc, mn, xs_t0, n_groups, g, cnt, sum_blk);
    }
}

IRAM_ATTR void q4_row_gemm_block(const int8_t * __restrict x_q_t0, const uint8_t * __restrict w_blk,
                                 int K_pad, int cnt, bool use_pie, int32_t * __restrict acc_out,
                                 int8_t * __restrict w_s8_scratch) {
    (void)use_pie;
    s3_rows(x_q_t0, w_blk, K_pad, cnt, acc_out, w_s8_scratch);
}

// The fused SiLU uses nearest-neighbor lookup. Store the table index
// exactly and spill only values in the positive, unbounded linear tail.
constexpr int zero_code = SiluLut::N+1, spill_code = zero_code+1;
IRAM_ATTR void q4_row_dequant_silu_minmax_16(const int32_t *ap, const float *ws, const float *wm,
                                             const float *bp, float xs, float xme, const float *stab,
                                             uint16_t *dst, float *spill, float &mn, float &mx) {
    for (int j=0; j<16; ++j) {
        float v = (float)ap[j] * (xs * ws[j]) + xme * wm[j] + bp[j];
        if (v >= SiluLut::XMAX) {
            dst[j]=spill_code;
            spill[j]=v;
        } else {
            int idx = v <= SiluLut::XMIN ? zero_code :
                int((v-SiluLut::XMIN)*SiluLut::INV_STEP+0.5f);
            dst[j]=idx;
            v=stab[idx];
        }
        mn=std::min(mn,v);
        mx=std::max(mx,v);
    }
}

template <typename Fn>
void dispatch_small_t_or_frames(int T, int n_blocks, Fn &&run_range) {
    if (T <= 16 && n_blocks >= 8 && get_num_threads() > 1) {
        int mid_b = ((n_blocks / 2) + 1) & ~1;
        if (mid_b >= n_blocks) mid_b = n_blocks / 2;
        parallel_pair([&]() { run_range(0, T, 0, mid_b); },
                      [&]() { run_range(0, T, mid_b, n_blocks); });
    } else {
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            run_range(t0, t1 - t0, 0, n_blocks);
        });
    }
}

// K151: both cores read the same activation rows but expand disjoint
// weight blocks. Bound the SRAM reservation and keep a small fallback
// for a fragmented heap. Never put a large activation matrix on stack.
// A three-second turn including both pads fits in 96 projection rows.
// shared_batches still limits wider inputs by the available internal RAM.
constexpr int max_batch = 96;
template <typename Compute, typename Finish>
void shared_batches(const int8_t *x, int T, int K, int blocks, Compute compute, Finish finish,
                    int capacity = max_batch) {
    if (T <= 0) return;
    int budget = 80*1024;
#ifdef ESP_PLATFORM
    if (T <= capacity && esp_ptr_internal(x)) {
        int mid=blocks/2;
        parallel_pair([&]() { compute(x,0,T,0,mid,0); },
                      [&]() { compute(x,0,T,mid,blocks,1); });
        finish(0,T);
        return;
    }
    // Keep headroom for capture, display and interrupt-time allocations.
    const int free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    budget = std::min(budget, std::max(0,free-32*1024));
#endif
    std::unique_ptr<void, decltype(&free_aligned)> buf(nullptr,free_aligned);
    // If SRAM cannot stage a useful batch, keep a bounded read-only
    // PSRAM window (<=16 KiB for this model) shared through the S3 cache.
    // A tiny buffer would force repeated expansion of every weight row.
    int batch = std::min({T,capacity,32,std::max(1,16384/K)});
    for (int cap : {80*1024,64*1024,58*1024,48*1024,44*1024,40*1024,24*1024,12*1024,4*1024}) {
        const int rows = std::min({T,capacity,std::min(cap,budget)/K});
        if (rows < batch) break;
        buf.reset(alloc_internal_only((size_t)rows*K));
        if (buf) {
            batch=rows;
            break;
        }
        budget=std::min(budget,rows*K-1);
    }
    for (int at = 0; at < T; at += batch) {
        int cnt = std::min(batch, T-at);
        const int8_t *src = x + (size_t)at*K;
        if (buf) {
            std::memcpy(buf.get(),src,(size_t)cnt*K);
            src = static_cast<const int8_t *>(buf.get());
        }
        const int mid = blocks/2;
        parallel_pair([&]() { compute(src,at,cnt,0,mid,0); },
                      [&]() { compute(src,at,cnt,mid,blocks,1); });
        finish(at,cnt);
    }
}

}  // namespace

// Reuse the same packed S3 kernel as the final Conv2 projection, before
// multiplying by input scales. The final scales depend on the entire turn.
void detail::preview_conv2(const int8_t *x, int rows, const uint8_t *w, int32_t *dots) {
    constexpr int k=1152, channels=128;
    auto run=[&](const int8_t *src,int at,int cnt,int b0,int b1,int) {
        alignas(16) int8_t tile[s3_tile_bytes];
        alignas(16) int32_t acc[max_batch*16];
        for(int bi=b0;bi<b1;++bi) {
            s3_rows(src,w+bi*k*8,k,cnt,acc,tile);
            for(int i=0;i<cnt;++i)
                std::memcpy(dots+(at+i)*channels+bi*16,acc+i*16,16*sizeof(int32_t));
        }
    };
    shared_batches(x,rows,k,channels/16,run,[](int,int){});
}

void matmul_q4_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                      const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t * /*staging_buf*/, size_t /*staging_bytes*/, bool add_to_out, float out_scale_mul) {
    const int n_blocks = N_pad / 16;
    const int n_groups = K_pad / group_size;
    const size_t blk_bytes = (size_t)n_groups * (size_t)group_size * 8;
    const size_t blk_sm_u16 = (size_t)n_groups * 32;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    SmallBuf<int32_t, 1024> xsum_buf((size_t)T * n_groups);
    compute_xsum_groups(x_q, T, K_pad, group_size, xsum_buf.data());

    dispatch_small_t_or_frames(T, n_blocks, [&](int t0, int cnt, int b0, int b1) {
        alignas(16) float sum_blk[16][16];
        const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;
        const int32_t *xs_t0 = xsum_buf.data() + (size_t)t0 * n_groups;

        for (int bi = b0; bi < b1; bi++) {
            const int o0 = bi * 16;
            const int sub_n = std::min(16, N - o0);
            q4_grp_gemm_block(xq_t0, w_pack + (size_t)bi * blk_bytes, w_sm_f16 + (size_t)bi * blk_sm_u16,
                              xs_t0, K_pad, group_size, n_groups, cnt, use_pie, sum_blk);

            const float *rs_p = use_asym ? (w_row_sum + o0) : nullptr;
            const float *bp_p = bias ? (bias + o0) : nullptr;
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const float *sp = sum_blk[ti];
                float *dst = out + (size_t)t * out_stride + o0;
                for (int o = 0; o < sub_n; o++) {
                    float v = sp[o] * xs + (bp_p ? bp_p[o] : 0.0f);
                    if (use_asym) v += xm * rs_p[o];
                    v *= out_scale_mul;
                    if (add_to_out) dst[o] += v;
                    else dst[o] = v;
                }
            }
        }
    });
}

void matmul_q4_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                               const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf, size_t staging_bytes) {
    float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
    matmul_q4_packed(x_q, x_scale, x_mid, T, K_pad, group_size, w_pack, w_sm_f16, w_row_sum, bias,
                     N, N, tmp, N, staging_buf, staging_bytes, false, 1.0f);
    apply_act_and_quant_rows(tmp, T, N, act, out_q, out_scale, out_mid);
    free_aligned(tmp);
}

#ifdef ESP_PLATFORM
extern "C" void asr_quant_lut(const uint16_t *,int8_t *,int,const float *,const float *);
extern "C" int asr_silu16(const int32_t *,const float *,float *,const float *,uint16_t *);
using Affine16 = void(const int32_t *,const float *,const float *,float *,int,int);
extern "C" Affine16 asr_project16, asr_add16, asr_add_mid16;
#endif

void matmul_q4_row_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                          const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                          int N, int N_pad, float *out, int out_stride,
                          int8_t * /*staging_buf*/, size_t /*staging_bytes*/, bool add_to_out, float out_scale_mul) {
    const int n_blocks = N_pad / 16;
    const size_t blk_bytes = asr_block_bytes(K_pad);
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    SmallBuf<float, 512> xm_eff_buf((size_t)T);
    compute_xsum_rows(x_q, x_scale, T, K_pad, xm_eff_buf.data());
    const float *xm_eff = xm_eff_buf.data();

    auto project = [&](const int8_t *xq_src, int t0, int cnt, int b0, int b1, int) {
        alignas(16) int8_t w_s8[s3_tile_bytes];
        alignas(16) int32_t acc_mf[max_batch * 16];
#ifdef ESP_PLATFORM
        const bool aligned = !(reinterpret_cast<uintptr_t>(out) & 15) && !(out_stride & 3);
        const bool vector = aligned && (add_to_out || (!use_asym && out_scale_mul==1.f));
        Affine16 *kernel = !add_to_out ? asr_project16 : (use_asym ? asr_add_mid16 : asr_add16);
        alignas(16) float rows[max_batch][4];
        if (vector) for (int i=0; i<cnt; ++i) {
            rows[i][0]=x_scale[t0+i];
            rows[i][1]=xm_eff[t0+i];
            rows[i][2]=use_asym ? x_mid[t0+i] : 0.f;
            rows[i][3]=out_scale_mul;
        }
#endif
        for (int bi = b0; bi < b1; bi++) {
            const int o0 = bi * 16;
            const int sub_n = std::min(16, N - o0);
            q4_row_gemm_block(xq_src, w_pack + (size_t)bi * blk_bytes, K_pad, cnt, use_pie, acc_mf, w_s8);

            const float *ws_p = w_scale + o0;
            const float *wm_p = w_min + o0;
            const float *rs_p = use_asym ? (w_row_sum + o0) : nullptr;
            const float *bp_p = bias ? (bias + o0) : nullptr;
#ifdef ESP_PLATFORM
            if (vector && sub_n==16) {
                alignas(16) float params[64];
                std::memcpy(params,ws_p,64);
                std::memcpy(params+16,wm_p,64);
                if (bp_p) std::memcpy(params+32,bp_p,64);
                else std::fill_n(params+32,16,0.f);
                if (rs_p) std::memcpy(params+48,rs_p,64);
                kernel(acc_mf,params,&rows[0][0],out+size_t(t0)*out_stride+o0,cnt,out_stride*4);
                continue;
            }
#endif
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xme = xm_eff[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const int32_t *ap = acc_mf + (size_t)ti * 16;
                float *dst = out + (size_t)t * out_stride + o0;
                if (out_scale_mul == 1.0f) {
                    if (add_to_out) {
                        if (use_asym) {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] += (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f);
                        } else {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] += (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + (bp_p ? bp_p[o] : 0.0f);
                        }
                    } else {
                        if (use_asym) {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] = (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f);
                        } else {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] = (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + (bp_p ? bp_p[o] : 0.0f);
                        }
                    }
                } else {
                    if (add_to_out) {
                        if (use_asym) {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] += ((float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f)) * out_scale_mul;
                        } else {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] += ((float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + (bp_p ? bp_p[o] : 0.0f)) * out_scale_mul;
                        }
                    } else {
                        if (use_asym) {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] = ((float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f)) * out_scale_mul;
                        } else {
                            for (int o = 0; o < sub_n; o++)
                                dst[o] = ((float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + (bp_p ? bp_p[o] : 0.0f)) * out_scale_mul;
                        }
                    }
                }
            }
        }
    };
    shared_batches(x_q, T, K_pad, n_blocks, project, [](int,int) {});

}

void matmul_q4_row_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                                   const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                                   int N, ActKind act,
                                   int8_t *out_q, float *out_scale, float *out_mid,
                                   int8_t * /*staging_buf*/, size_t /*staging_bytes*/) {
    const size_t blk_bytes = asr_block_bytes(K_pad);
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    // Each half of the projection now handles the full batch. Keep
    // the original dequantization order, SiLU table and row extrema.
    if (act == ACT_SILU && !use_asym && N == 1024 && K_pad == 256) {
        const auto &lut = silu_lut();
        AlignedBuf<float> lut_buf(SiluLut::N+2,true);
        std::memcpy(lut_buf.data(),lut.tab,sizeof(lut.tab));
        lut_buf[zero_code]=0.f;
        const float *stab = lut_buf.data();
        SmallBuf<float, 512> sums(T);
        compute_xsum_rows(x_q, x_scale, T, K_pad, sums.data());
        // Pad each 2048-byte row by one cache line to avoid cache set conflicts.
        constexpr int pitch = 1024 + 32;
        int capacity = std::min(T,max_batch);
        AlignedBuf<uint16_t> tmp;
        // Space for the worst case, but only access entries tagged spill_code.
        AlignedBuf<float> spill;
        for (;;) {
            try {
                // A small batch can keep the SiLU indices in SRAM
                // through the second pass that computes the row scale.
                tmp.reset((size_t)capacity*pitch+32,capacity<=26);
                spill.reset((size_t)capacity*1024);
                if (!spill.data()) throw std::bad_alloc();
                if (!tmp.data()) throw std::bad_alloc();
                break;
            } catch (const std::bad_alloc &) {
                if (capacity <= 8) throw;
                capacity /= 2;
            }
        }
        // alloc_aligned guarantees 32 bytes. Start the first row on a full line.
        uint16_t *base = tmp.data() + ((reinterpret_cast<uintptr_t>(tmp.data()) & 63) ? 16 : 0);
        float lo[2][max_batch], hi[2][max_batch];
        auto project = [&](const int8_t *src, int at, int cnt, int b0, int b1, int side) {
            alignas(16) int8_t tile[s3_tile_bytes];
            alignas(16) int32_t acc[max_batch * 16];
            std::fill_n(lo[side],cnt,1e30f);
            std::fill_n(hi[side],cnt,-1e30f);
            for (int bi=b0; bi<b1; ++bi) {
                const int col=bi*16;
                q4_row_gemm_block(src,w_pack+(size_t)bi*blk_bytes,K_pad,cnt,use_pie,acc,tile);
                alignas(16) float channel[48];
                float *ws=channel, *wm=channel+16, *bp=channel+32;
                std::memcpy(ws,w_scale+col,64);
                std::memcpy(wm,w_min+col,64);
                if (bias) std::memcpy(bp,bias+col,64);
                else std::fill_n(bp,16,0.f);
                for (int i=0; i<cnt; ++i) {
#ifdef ESP_PLATFORM
                    alignas(16) float params[7]={x_scale[at+i],sums.data()[at+i],
                        lo[side][i],hi[side][i],SiluLut::XMAX,SiluLut::INV_STEP,.5f};
                    if (asr_silu16(acc+16*i,channel,params,stab,base+i*pitch+col)) {
                        lo[side][i]=params[2];
                        hi[side][i]=params[3];
                        continue;
                    }
#endif
                    q4_row_dequant_silu_minmax_16(acc+16*i,ws,wm,bp,
                        x_scale[at+i],sums.data()[at+i],stab,base+i*pitch+col,spill.data()+1024*i+col,lo[side][i],hi[side][i]);
                }
            }
        };
        auto finish = [&](int at, int cnt) {
            parallel_for_chunks(cnt,balanced_chunk(cnt,16),[&](int first,int end) {
                alignas(16) int8_t row[1024];
                for (int i=first; i<end; ++i) {
                    alignas(16) float p[1024];
                    const uint16_t *codes=base+i*pitch;
                    const float mn=std::min(lo[0][i],lo[1][i]);
                    const float mx=std::max(hi[0][i],hi[1][i]);
#ifdef ESP_PLATFORM
                    // A linear-tail spill is >= XMAX and participates in
                    // the row maximum. All smaller rows contain only indices.
                    const float half=.5f*(mx-mn);
                    if (mx < SiluLut::XMAX && half >= 1e-12f) {
                        const float param[]={mn,127.f/half,.5f};
                        out_scale[at+i]=half/127.f;
                        out_mid[at+i]=.5f*(mn+mx);
                        asr_quant_lut(codes,row,N/4,param,stab);
                        std::memcpy(out_q+size_t(at+i)*N,row,N);
                        continue;
                    }
#endif
                    for(int j=0;j<1024;++j) {
                        const int idx=codes[j];
                        p[j]=idx==spill_code ? spill[1024*i+j] : stab[idx];
                    }
                    finalize_asym_quant_split_row(p,p+512,512,mn,mx,
                        row,out_q+(size_t)(at+i)*N,out_scale[at+i],out_mid[at+i]);
                }
            });
        };
        shared_batches(x_q,T,K_pad,N/16,project,finish,capacity);
        return;
    }

    float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
    matmul_q4_row_packed(x_q, x_scale, x_mid, T, K_pad, w_pack, w_scale, w_min, w_row_sum, bias,
                         N, N, tmp, N, nullptr, 0, false, 1.0f);
    apply_act_and_quant_rows(tmp, T, N, act, out_q, out_scale, out_mid);
    free_aligned(tmp);
}

}  // namespace chibi_asr
