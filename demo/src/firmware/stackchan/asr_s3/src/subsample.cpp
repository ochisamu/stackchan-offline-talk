// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"
#include "repeated_edges.h"
#ifdef ESP_PLATFORM
extern "C" void asr_gelu(const float *,float *,int,const float *);
extern "C" void asr_conv1(const float *,const float *,const float *,float *);
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#endif

#include <algorithm>
#include <cstring>

namespace chibi_asr {
namespace detail {

int run_subsample_tiled(const Recognizer &rec, const float *mel, int T_mel, float *out, ConvCache *cache) {
    const auto &cfg = rec.config();
    const int t1 = (T_mel >= 3) ? ((T_mel - 3) / 2 + 1) : 0;
    const int T_enc = (t1 >= 3) ? ((t1 - 3) / 2 + 1) : 0;
    if (T_enc <= 0) return 0;

    const int n_mels = cfg.n_mels;           // 80
    const int ch = cfg.subsample_channels;   // 128
    const int f1 = (n_mels - 3) / 2 + 1;     // 39
    const int f2 = (f1 - 3) / 2 + 1;         // 19
    const int d = cfg.d;                     // 256

    const float *c1_w = rec.tensor("subsample.conv1.weight").f32();  // [128, 9]
    const float *c1_b = rec.tensor("subsample.conv1.bias").f32();
    // Both cores reuse the same 5 KiB of filters for every mel patch.
    AlignedBuf<float> filters(10*ch, true);
#ifdef ESP_PLATFORM
    for(int i=0;i<ch;i+=4)
        for(int j=0;j<9;++j)
            for(int k=0;k<4;++k) filters[i*9+j*4+k]=c1_w[(i+k)*9+j];
#else
    std::memcpy(filters.data(),c1_w,9*ch*sizeof(float));
#endif
    std::memcpy(filters.data()+9*ch,c1_b,ch*sizeof(float));
    c1_w = filters.data();
    c1_b = c1_w+9*ch;
    const auto  &c2_w = rec.tensor("subsample.conv2.weight");        // [128, 1152]
    const float *c2_b = rec.tensor("subsample.conv2.bias").f32();
    const auto  &out_w = rec.tensor("subsample.out.weight");         // [256, 2432]
    const float *out_b = rec.tensor("subsample.out.bias").f32();
    const auto  &glut = gelu_lut();

    // Two 3x3, stride-2 convolutions see precisely 7 consecutive mel rows.
    // Padding often gives identical edge windows. Reuse one output only
    // after a byte comparison, preserving every encoder frame and position.
    const bool preparing = !out;
    // A continued preview initializes only the newly available mel windows.
    const auto edges=preparing && cache && cache->next>=0 ? RepeatedEdges(T_enc)
                    : RepeatedEdges(T_enc,mel,4*n_mels,7*n_mels);
    int first=edges.first, end=edges.end;
    if (c2_w.dtype!=DTYPE_Q4_PACKED || c2_w.group_size!=ConvCache::width ||
        c2_w.cols_pad!=ConvCache::width || c2_w.rows_pad!=ConvCache::channels) cache=nullptr;
    if (preparing) {
        if (!cache) return 0;
        if (cache->start<0) cache->next=cache->start=first;
        first=cache->next;
        end=std::min(end,cache->start+ConvCache::frames);
        if (first>=end) return 0;
    }
    alignas(16) float ws[128],wm[128],bp[128];
    if (cache && !preparing) {
        std::memcpy(ws,c2_w.scale,sizeof(ws));
        std::memcpy(wm,c2_w.scale+c2_w.rows_pad,sizeof(wm));
        std::memcpy(bp,c2_b,sizeof(bp));
    }

    // Two frames of quantized Conv2 patches fit in about 43 KiB.
    // Stage 16 projection rows together to amortize weight expansion.
    constexpr int TILE_E = 2, PROJ_E = 16;
    static_assert(TILE_E * 9 >= PROJ_E);
    static_assert(PROJ_E % TILE_E == 0);
    // Four frequency bands of up to five outputs. Keep three rows per
    // worker; at the time boundary save only the last row of each band.
    constexpr int band = 5;
    const int bands = (f2+band-1)/band;
    const int pitch = (2*band+1)*ch;
    AlignedBuf<float> carry(bands*pitch,true);
    AlignedBuf<int8_t> im2col_q(preparing ? 0 : (size_t)TILE_E * f2 * (9 * ch),true);
    AlignedBuf<float>  im2col_s((size_t)TILE_E * f2);
    AlignedBuf<float>  c2_buf(preparing ? 0 : (size_t)TILE_E * f2 * ch);

    const int width = f2*ch;
    AlignedBuf<int8_t> projection_q(preparing ? 0 : size_t(PROJ_E)*width);
    float projection_s[PROJ_E];
    int pending=0;

    for (int e0 = first; e0 < end; e0 += TILE_E) {
        rec.check_cancel();
#ifdef ESP_PLATFORM
        if ((e0-first)%8 == 0) vTaskDelay(1);
#endif
        const int ec = std::min(TILE_E, end - e0);
        const int c1_t0 = 2 * e0;
        const int rows_c2 = ec * f2;
        const int k_c2 = 9*ch;
        const int offset=cache ? (e0-cache->start)*f2 : 0;
        const int cached=cache && !preparing ? (cache->next-e0)*f2 : 0;
        bool hit[TILE_E*19]{};
        auto fill = [&](float *row, int ti, int start, int count) {
            const int m0 = (c1_t0 + ti) * 2;
            const float *r0 = mel + (size_t)(m0 + 0) * n_mels;
            const float *r1 = mel + (size_t)(m0 + 1) * n_mels;
            const float *r2 = mel + (size_t)(m0 + 2) * n_mels;
            for (int fi = 0; fi < 2*count+1; fi++) {
                const int mf = start*4 + fi*2;
                const float p0 = r0[mf], p1 = r0[mf + 1], p2 = r0[mf + 2];
                const float p3 = r1[mf], p4 = r1[mf + 1], p5 = r1[mf + 2];
                const float p6 = r2[mf], p7 = r2[mf + 1], p8 = r2[mf + 2];
                float *dst = row + fi*ch;
#ifdef ESP_PLATFORM
                const float pixels[9]={p0,p1,p2,p3,p4,p5,p6,p7,p8};
                asr_conv1(pixels,c1_w,c1_b,dst);
                asr_gelu(dst,dst,32,glut.tab);
#else
                for (int oc = 0; oc < ch; oc++) {
                    const float *w = c1_w + oc * 9;
                    float v = c1_b[oc]
                        + p0 * w[0] + p1 * w[1] + p2 * w[2]
                        + p3 * w[3] + p4 * w[4] + p5 * w[5]
                        + p6 * w[6] + p7 * w[7] + p8 * w[8];
                    dst[oc] = glut(v);
                }
#endif
            }
        };
        AlignedBuf<float> ring(2*3*pitch,true);
        auto run = [&](int side) {
            alignas(16) float patch[1152];
            alignas(16) int8_t local[1152];
            for (int bi=side; bi<bands; bi+=2) {
                const int start = bi*band;
                const int count = std::min(band, f2-start);
                float *top = ring.data() + side*3*pitch;
                float *mid = top+pitch, *bottom = mid+pitch;
                float *saved = carry.data()+bi*pitch;
                const size_t bytes = (2*count+1)*ch*sizeof(float);
                if (e0 == first) fill(top,0,start,count);
                else std::memcpy(top,saved,bytes);
                for (int ei=0; ei<ec; ++ei) {
                    fill(mid,ei*2+1,start,count);
                    fill(bottom,ei*2+2,start,count);
                    for (int j=0; j<count; ++j) {
                        float *p=patch;
                        for (const float *row : {top,mid,bottom}) {
                            std::memcpy(p,row+2*j*ch,3*ch*sizeof(float));
                            p+=3*ch;
                        }
                        const int r=ei*f2+start+j;
                        im2col_s[r]=quantize_row_s8(patch,k_c2,k_c2,local);
                        const int idx=offset+r;
                        if (preparing) {
                            int32_t sum=0;
                            for (int k=0;k<k_c2;++k) sum+=local[k];
                            cache->sums[idx]=sum;
                            std::memcpy(cache->patches.data()+idx*k_c2,local,k_c2);
                        } else if (cache && idx>=0 && r<cached &&
                                   !std::memcmp(cache->patches.data()+idx*k_c2,local,k_c2)) {
                            // Quantized inputs match, but the floating scale can
                            // still differ. Follow matmul_q4_row_packed exactly.
                            const int32_t *acc=cache->dots.data()+idx*ch;
                            const float xs=im2col_s[r], xe=xs*float(cache->sums[idx]);
                            float *dst=c2_buf.data()+r*ch;
                            for (int k=0;k<128;++k)
                                dst[k]=float(acc[k])*(xs*ws[k])+xe*wm[k]+bp[k];
                            hit[r]=true;
                        } else {
                            std::memcpy(im2col_q.data()+(size_t)r*k_c2,local,k_c2);
                        }
                    }
                    std::swap(top,bottom);
                }
                if (e0+ec<end) std::memcpy(saved,top,bytes);
            }
        };
        parallel_pair([&]{run(0);},[&]{run(1);});
        // Release internal RAM before staging the input rows for Conv2.
        ring.reset(0);
        if (preparing) {
            rec.check_cancel();
            preview_conv2(cache->patches.data()+offset*k_c2,rows_c2,c2_w.u8(),
                          cache->dots.data()+offset*ch);
            cache->next=e0+ec;
            continue;
        }
        // Pack only misses. A shorter input, a changed gain, or a
        // changed leading trim can never authorize stale convolution data.
        int missing=0;
        int indices[TILE_E*19];
        for (int r=0;r<rows_c2;++r) {
            if (hit[r]) continue;
            if (missing!=r) {
                std::memcpy(im2col_q.data()+missing*k_c2,im2col_q.data()+r*k_c2,k_c2);
                im2col_s[missing]=im2col_s[r];
            }
            indices[missing++]=r;
        }
        if (cache) cache->reused+=rows_c2-missing;
        if (missing) {
            const bool partial=missing<rows_c2;
            AlignedBuf<float> tmp(partial ? missing*ch : 0);
            matmul_packed(im2col_q.data(), im2col_s.data(), nullptr, missing,
                          c2_w, c2_b, partial ? tmp.data() : c2_buf.data(), ch,
                          rec.staging(), rec.staging_bytes());
            if (partial)
                for (int j=0;j<missing;++j)
                    std::memcpy(c2_buf.data()+indices[j]*ch,tmp.data()+j*ch,ch*sizeof(float));
        }
        // Keep GELU results in the worker's local RAM through quantization.
        // Accumulate the narrower output rows across tiles.
        parallel_for_chunks(ec,balanced_chunk(ec,4),[&](int a,int b) {
            alignas(16) float row[19*128];
            for (int i=a; i<b; ++i) {
                const float *src = c2_buf.data() + (size_t)i*width;
#ifdef ESP_PLATFORM
                asr_gelu(src,row,width/4,glut.tab);
#else
                for (int j=0; j<width; ++j) row[j]=glut(src[j]);
#endif
                projection_s[pending+i] = quantize_row_s8(row,width,width,
                    projection_q.data()+(size_t)(pending+i)*width);
            }
        });
        pending += ec;
        if (pending == PROJ_E || e0+ec == end) {
            // Conv2 is done with this tile. Reuse its aligned staging
            // buffer so the two projections never compete for SRAM.
            std::memcpy(im2col_q.data(),projection_q.data(),size_t(pending)*width);
            matmul_packed(im2col_q.data(),projection_s,nullptr,pending,
                          out_w,out_b,out+(size_t)(e0+ec-pending)*d,d,
                          rec.staging(),rec.staging_bytes());
            pending=0;
        }
    }

    if (out) edges.restore(out, d);
    return T_enc;
}

}  // namespace detail
}  // namespace chibi_asr
