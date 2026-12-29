#pragma once
#include <algorithm>
#include <cstring>
#include <cstdint>
#ifdef ESP_PLATFORM
extern "C" void chibi_dot8_tile(const int8_t *,const int8_t *,int,int,int32_t *);
extern "C" void asr_unpack(const void *,void *,int,const void *);
alignas(16) inline constexpr uint32_t nibble_mask[4]={0x0f0f0f0f,0x0f0f0f0f,0x0f0f0f0f,0x0f0f0f0f};
inline bool vector_unpack=false;
extern "C" void asr_dot64(const int8_t *,const int8_t *,int,int,int32_t *);
extern "C" void asr_dot256(const int8_t *,const int8_t *,int,int,int32_t *);
using AsrDot = decltype(&chibi_dot8_tile);
inline AsrDot s3_dot64 = chibi_dot8_tile, s3_dot256 = chibi_dot8_tile;
#else
static void chibi_dot8_tile(const int8_t *x,const int8_t *w,int k,int rows,int32_t *out) {
    for(int r=0;r<rows;++r) {
        int32_t v=0;
        for(int i=0;i<k;++i) v+=x[i]*w[k*r+i];
        out[r]=v;
    }
}
#endif
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
// Quantized projection in the browser. Keep four outputs and two frames
// in registers. Extending each row once per tile preserves every signed
// product, with the same integer sum as the portable path.
static inline int32_t asr_sum4(v128_t v) {
    v = wasm_i32x4_add(v,wasm_i32x4_shuffle(v,v,2,3,0,1));
    return wasm_i32x4_extract_lane(v,0) + wasm_i32x4_extract_lane(v,1);
}
static inline void browser_rows(const int8_t *x,const int8_t *weights,
        int stride,int rows,int frames,int32_t *out) {
    if ((stride & 7) || (rows & 3) || rows*stride>4864) {
        for (int t=0;t<frames;++t)
            chibi_dot8_tile(x+t*stride,weights,stride,rows,out+16*t);
        return;
    }
    // Reuse the expanded rows across the batch. Increasing the local
    // scratch size here is specific to the browser build.
    alignas(16) int16_t wide[4864];
    for (int i=0;i<rows*stride;i+=8)
        wasm_v128_store(wide+i,wasm_i16x8_load8x8(weights+i));
    int t=0;
    for (;t+1<frames;t+=2) {
        for (int r=0;r<rows;r+=4) {
            v128_t sums[2][4]={};
            for (int i=0;i<stride;i+=8) {
                const auto a=wasm_i16x8_load8x8(x+t*stride+i);
                const auto b=wasm_i16x8_load8x8(x+(t+1)*stride+i);
                #pragma clang loop unroll(full)
                for (int j=0;j<4;++j) {
                    const auto w=wasm_v128_load(wide+(r+j)*stride+i);
                    sums[0][j]=wasm_i32x4_add(sums[0][j],wasm_i32x4_dot_i16x8(a,w));
                    sums[1][j]=wasm_i32x4_add(sums[1][j],wasm_i32x4_dot_i16x8(b,w));
                }
            }
            #pragma clang loop unroll(full)
            for (int j=0;j<4;++j) {
                out[t*16+r+j]=asr_sum4(sums[0][j]);
                out[(t+1)*16+r+j]=asr_sum4(sums[1][j]);
            }
        }
    }
    if (t<frames) chibi_dot8_tile(x+t*stride,weights,stride,rows,out+16*t);
}
#endif
// ASR6 has 256, 1024, 1152 and 2432 input columns. Fit at least two
// complete weight rows in local SRAM, even for the widest projection.
constexpr int s3_tile_bytes = 2 * 2432;
constexpr size_t asr_block_bytes(int stride) {
#ifdef K151_FULL_Q3
    if (stride == 256 || stride == 1024) return size_t(stride)*6;
#endif
    return size_t(stride)*8;
}
#ifdef K151_FULL_Q3
#ifdef ESP_PLATFORM
extern "C" void asr_unpack3(const void *,void *,int,const void *);
alignas(16) inline constexpr uint32_t q3_masks[12]={
    0x07070707,0x07070707,0x07070707,0x07070707,
    0x03030303,0x03030303,0x03030303,0x03030303,
    0x04040404,0x04040404,0x04040404,0x04040404};
inline bool vector_unpack3=false;
#endif
// Three 128-bit vectors hold eight vectors of unsigned three-bit weights.
// Extract two planes from each byte and reassemble the last two vectors.
static inline void unpack_q3_tile(const uint8_t *ptr, int8_t *tile, int bytes) {
#ifdef ESP_PLATFORM
    if (vector_unpack3) {
        asr_unpack3(ptr,tile,bytes/128,q3_masks);
        return;
    }
#endif
    using Word [[gnu::may_alias]] = uint32_t;
    const Word *src=reinterpret_cast<const Word *>(ptr);
    Word *dst=reinterpret_cast<Word *>(tile);
    for (; bytes>0; bytes-=128,src+=12,dst+=32) {
        #pragma GCC unroll 4
        for (int j=0;j<4;++j) {
            const uint32_t x=src[j], y=src[j+4], z=src[j+8];
            constexpr uint32_t mask=0x07070707u;
            dst[j]=x&mask;
            dst[j+4]=(x>>3)&mask;
            dst[j+8]=y&mask;
            dst[j+12]=(y>>3)&mask;
            dst[j+16]=z&mask;
            dst[j+20]=(z>>3)&mask;
            dst[j+24]=((x>>6)&0x03030303u)|((z>>4)&0x04040404u);
            dst[j+28]=((y>>6)&0x03030303u)|((z>>5)&0x04040404u);
        }
    }
}
#endif
template<int Width>
static inline void s3_full_rows(const int8_t *__restrict x,const uint8_t *__restrict w,
                                int stride,int frames,int32_t *__restrict out,int8_t *__restrict tile) {
    if constexpr (Width != 0) stride=Width;
    // Split along outputs, not the reduction axis. Each accumulator can
    // stay in ACCX until all columns are consumed. At most 2432*128*15
    // fits int32. Rows start on 16-byte boundaries in the S3 model.
    const int rows = stride<=256 ? 16 : stride<=512 ? 8 : stride<=1152 ? 4 : 2;
    using Word [[gnu::may_alias]] = uint32_t;
    const Word *src = reinterpret_cast<const Word *>(w);
    Word *dst = reinterpret_cast<Word *>(tile);
    const int words = rows * stride / 8;
#ifdef ESP_PLATFORM
    const auto dot = stride == 256 ? s3_dot256 : chibi_dot8_tile;
#else
    const auto dot = chibi_dot8_tile;
#endif
    for (int o=0; o<16; o+=rows) {
#ifdef K151_FULL_Q3
        if constexpr (Width==256 || Width==1024) {
            unpack_q3_tile(reinterpret_cast<const uint8_t *>(src),tile,rows*stride);
            src += words*3/4;
#ifdef __wasm_simd128__
            browser_rows(x,tile,stride,rows,frames,out+o);
#else
            for (int t=0; t<frames; ++t)
                dot(x+stride*t,tile,stride,rows,out+16*t+o);
#endif
            continue;
        }
#endif
#ifdef ESP_PLATFORM
        if (vector_unpack && words%4==0 && !(reinterpret_cast<uintptr_t>(src)&15))
            asr_unpack(src,dst,words/4,nibble_mask);
        else
#endif
        #pragma GCC unroll 4
        for (int j=0; j<words; ++j) {
            const uint32_t word=src[j];
            dst[2*j]=word & 0x0f0f0f0fu;
            dst[2*j+1]=(word>>4) & 0x0f0f0f0fu;
        }
        src += words;
#ifdef __wasm_simd128__
        browser_rows(x,tile,stride,rows,frames,out+o);
#else
        for (int t=0; t<frames; ++t)
            dot(x+stride*t,tile,stride,rows,out+16*t+o);
#endif
    }
}
static inline void s3_rows(const int8_t *x,const uint8_t *w,int stride,int frames,int32_t *out,int8_t *tile) {
    // Use fixed bounds for the hot projection shapes only.
    switch (stride) {
        case 256: return s3_full_rows<256>(x,w,stride,frames,out,tile);
        case 1024: return s3_full_rows<1024>(x,w,stride,frames,out,tile);
        case 1152: return s3_full_rows<1152>(x,w,stride,frames,out,tile);
        case 2432: return s3_full_rows<2432>(x,w,stride,frames,out,tile);
        default: return s3_full_rows<0>(x,w,stride,frames,out,tile);
    }
}
