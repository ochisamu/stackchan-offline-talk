// Modified for StackChan K151 ESP32-S3. See stackchan/asr_s3/README.md.
// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"
#include "repeated_edges.h"
#ifdef ESP_PLATFORM
extern "C" void asr_conv1(const float *,const float *,const float *,float *);
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#endif

#include <algorithm>
#include <cstring>

namespace chibi_asr {
namespace detail {

int run_subsample_tiled(const Recognizer &rec, const float *mel, int T_mel, float *out) {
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
    const RepeatedEdges edges(T_enc, mel, 4*n_mels, 7*n_mels);
    const int first = edges.first, end = edges.end;

    // Leave room in PSRAM for captured PCM and the resident dialogue model.
    constexpr int TILE_E = 8;
    // Four frequency bands of up to five outputs. Keep three rows per
    // worker; at the time boundary save only the last row of each band.
    constexpr int band = 5;
    const int bands = (f2+band-1)/band;
    const int pitch = (2*band+1)*ch;
    AlignedBuf<float> carry(bands*pitch);
    AlignedBuf<int8_t> im2col_q((size_t)TILE_E * f2 * (9 * ch));
    AlignedBuf<float>  im2col_s((size_t)TILE_E * f2);
    AlignedBuf<float>  c2_buf((size_t)TILE_E * f2 * ch);

    const int width = f2*ch;
    AlignedBuf<int8_t> projection_q((size_t)(2*TILE_E)*width);
    float projection_s[2*TILE_E];
    int pending=0;

    for (int e0 = first; e0 < end; e0 += TILE_E) {
        rec.check_cancel();
#ifdef ESP_PLATFORM
        vTaskDelay(1);
#endif
        const int ec = std::min(TILE_E, end - e0);
        const int c1_t0 = 2 * e0;
        const int rows_c2 = ec * f2;
        const int k_c2 = 9*ch;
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
                for (int oc=0;oc<128;++oc) dst[oc]=glut(dst[oc]);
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
                        std::memcpy(im2col_q.data()+(size_t)r*k_c2,local,k_c2);
                    }
                    std::swap(top,bottom);
                }
                if (e0+ec<end) std::memcpy(saved,top,bytes);
            }
        };
        parallel_pair([&]{run(0);},[&]{run(1);});
        // Release internal RAM before staging the input rows for Conv2.
        ring.reset(0);
        // Conv2 GEMM -> c2_buf[ec, f2, 128] + GELU
        matmul_packed(im2col_q.data(), im2col_s.data(), nullptr, rows_c2,
                      c2_w, c2_b, c2_buf.data(), ch, rec.staging(), rec.staging_bytes());
        // Keep GELU results in the worker's local RAM through quantization.
        // Two compact tiles share one pass over the large output projection.
        parallel_for_chunks(ec,balanced_chunk(ec,4),[&](int a,int b) {
            alignas(16) float row[19*128];
            for (int i=a; i<b; ++i) {
                const float *src = c2_buf.data() + (size_t)i*width;
                for (int j=0; j<width; ++j) row[j]=glut(src[j]);
                projection_s[pending+i] = quantize_row_s8(row,width,width,
                    projection_q.data()+(size_t)(pending+i)*width);
            }
        });
        pending += ec;
        if (pending == 2*TILE_E || e0+ec == end) {
            matmul_packed(projection_q.data(),projection_s,nullptr,pending,
                          out_w,out_b,out+(size_t)(e0+ec-pending)*d,d,
                          rec.staging(),rec.staging_bytes());
            pending=0;
        }
    }

    edges.restore(out, d);
    return T_enc;
}

}  // namespace detail
}  // namespace chibi_asr
