// K151: translate the S3 row-packed Q4_1 blocks into 16 rows of up to 256
// signed bytes, sharing each tile across frames. The raw nibbles are 0..15;
// the caller applies the row minimum and scale after the integer reduction.
#pragma once
#include <algorithm>
#include <cstring>
#include <cstdint>
#ifdef ESP_PLATFORM
extern "C" void chibi_dot8_tile(const int8_t *,const int8_t *,int,int,int32_t *);
#else
static void chibi_dot8_tile(const int8_t *x,const int8_t *w,int k,int rows,int32_t *out) {
    for(int r=0;r<rows;++r) {
        int32_t v=0;
        for(int i=0;i<k;++i) v+=x[i]*w[k*r+i];
        out[r]=v;
    }
}
#endif
static inline void s3_rows(const int8_t *x,const uint8_t *w,int stride,int frames,int32_t *out,int8_t *tile) {
    for(int start=0;start<stride;start+=256) {
        const int k=std::min(256,stride-start);
        for(int o=0;o<16;o++) {
            // The ASR6 TOC, strides, subtiles and scratch buffers are
            // all at least word aligned. In the ESP-IDF build the
            // former 4-byte copies each emitted a call on Xtensa.
            using Word [[gnu::may_alias]] = uint32_t;
            const auto *src=reinterpret_cast<const Word *>(w+(o*stride+start)/2);
            auto *dst=reinterpret_cast<Word *>(tile+o*k);
            #pragma GCC unroll 4
            for(int j=0;j<k/8;++j) {
                const uint32_t word=src[j];
                dst[2*j]=word & 0x0f0f0f0fu;
                dst[2*j+1]=(word>>4) & 0x0f0f0f0fu;
            }
        }
        for(int t=0;t<frames;t++) {
            alignas(16) int32_t tmp[16];
            auto *dst=out+16*t;
            chibi_dot8_tile(x+stride*t+start,tile,k,16,start?tmp:dst);
            if(start) for(int i=0;i<16;i++) dst[i]+=tmp[i];
        }
    }
}
