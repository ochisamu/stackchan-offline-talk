// SPDX-License-Identifier: Apache-2.0
// StackChan browser port of the Ralomi 990k W16A16 stream100 path.
// The graph and vocabulary are from ayousanz/Ralomi. See NOTICE and LICENSE.
#include "features.h"
#include "mora_beam.hpp"
#include <emscripten.h>
#include <wasm_simd128.h>
#include <malloc.h>
#include <unistd.h>
using I=int16_t;
#define API extern "C" EMSCRIPTEN_KEEPALIVE
static constexpr const char *vocab[]={
#include "vocabulary.inc"
};
static_assert(std::size(vocab)==mora_prior::size);
alignas(16) static I data[4334768/2];
alignas(16) static I history[8][8][216];
alignas(16) static I row[285][320];
static float pcm[16000*12],mel[100*40];
static bool ready;
static I *weights(int offset){return data+offset/2;}
static I saturate(int64_t x){return I(std::clamp<int64_t>(x,-32768,32767));}
static I rounded(int64_t x,int shift){return saturate(shift?(x+(int64_t(1)<<(shift-1)))>>shift:x);}
static void unpack(I *w,int k,int n){
    // ESP-DL packs groups of eight output channels. The remaining
    // columns of the 157-class output head are already contiguous.
    I tmp[320*8];
    for(int j=0;j+8<=n;j+=8){
        I *p=w+j*k;
        for(int i=0;i<k;i++)for(int c=0;c<8;c++)tmp[c*k+i]=p[i*8+c];
        std::memcpy(p,tmp,8*k*sizeof(I));
    }
}
static void linear(const I *a,const I *w,I *out,int k,int n,int shift) {
    for(int j=0;j<n;j++,w+=k){
        v128_t s=wasm_i64x2_splat(0);
        for(int i=0;i<k;i+=8){
            v128_t z=wasm_i32x4_dot_i16x8(wasm_v128_load(a+i),wasm_v128_load(w+i));
            s=wasm_i64x2_add(s,wasm_i64x2_extend_low_i32x4(z));
            s=wasm_i64x2_add(s,wasm_i64x2_extend_high_i32x4(z));
        }
        out[j]=rounded(wasm_i64x2_extract_lane(s,0)+wasm_i64x2_extract_lane(s,1),shift);
    }
}
static void norm(const I *x,const I *gain,const I *bias,I *dest,int n,float unit,float scale,float off) {
    int sum=0;
    for(int i=0;i<n;++i)sum+=x[i];
    float mean=float(sum)/n,var=0;
    for(int i=0;i<n;++i){float v=x[i]-mean;var+=v*v;}
    float inv=unit/std::sqrt(var*(unit*unit)/n+1e-5f);
    for(int i=0;i<n;++i)dest[i]=saturate(std::floor((x[i]-mean)*inv*(gain[i]*scale)+bias[i]*off+.5f));
}
static void add(const I *a,const I *b,I *y,int n){for(int i=0;i<n;i++)y[i]=saturate(int(a[i])+b[i]);}
static void mul(const I *a,const I *b,I *y,int n,int shift){for(int i=0;i<n;i++)y[i]=rounded(int(a[i])*b[i],shift);}
static void rescale(const I *a,I *y,int n,int shift){for(int i=0;i<n;i++)y[i]=rounded(a[i],shift);}
static void relu(const I *a,I *y,int n){for(int i=0;i<n;i++)y[i]=std::max<I>(0,a[i]);}
#include "plan.inc"

API I* model(){return data;}
API int init(){
    if(std::memcmp(data,"EDL2",4)!=0||ready)return 0;
    prepare();ralomi::features_init();ready=true;
    return 1;
}
API int extent(){return static_cast<int>(reinterpret_cast<uintptr_t>(sbrk(0)));}
API int live(){return mallinfo().uordblks;}
API float* samples(){return pcm;}
API const char* run(int count){
    if(!ready||count<0||count>int(std::size(pcm)))return nullptr;
    static std::string text;
    text.clear();
    MoraBeam beam;
    beam.reset(count<=4*ralomi::kSampleRate);
    std::memset(history,0,sizeof history);
    int steps=ralomi::frame_count(count)/4;
    for(int start=0;start<steps;start+=25){
        int take=std::min(25,steps-start);
        ralomi::log_mel(pcm+start*640,(4*take-1)*160+400,mel);
        for(int t=0;t<take;t++){
            I frame[160];
            for(int i=0;i<160;i++)frame[i]=saturate(std::floor(mel[t*160+i]*1024.f+.5f));
            beam.step(step(frame,(start+t)&7),157,1.f/128);
        }
    }
    for(unsigned char id:beam.best())text+=vocab[id];
    return hasSpokenMora(text.c_str())?text.c_str():"";
}
