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
// ASR6 has 256, 1024, 1152 and 2432 input columns. Fit at least two
// complete weight rows in local SRAM, even for the widest projection.
constexpr int s3_tile_bytes = 2 * 2432;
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
        for (int t=0; t<frames; ++t)
            dot(x+stride*t,tile,stride,rows,out+16*t+o);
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
