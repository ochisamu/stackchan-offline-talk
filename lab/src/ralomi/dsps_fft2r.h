// SPDX-License-Identifier: Apache-2.0
// Portable radix-2 decimation in frequency. The compact K151 frontend
// gathers the nonnegative bins directly from bit-reversed order.
#pragma once
#include <cmath>
static float twiddle[512];
static void dsps_fft2r_init_fc32(void*, int n) {
    for(int i=0;i<n/2;i++){
        twiddle[2*i]=std::cos(2*M_PI*i/n);
        twiddle[2*i+1]=-std::sin(2*M_PI*i/n);
    }
}
static void dsps_fft2r_fc32(float *x,int n) {
    for(int span=n;span>=2;span/=2){
        for(int start=0;start<n;start+=span){
            for(int j=0;j<span/2;j++){
                float *a=x+2*(start+j), *b=a+span;
                const float *w=twiddle+2*j*(n/span);
                float re=a[0]-b[0], im=a[1]-b[1];
                a[0]+=b[0]; a[1]+=b[1];
                b[0]=re*w[0]-im*w[1]; b[1]=im*w[0]+re*w[1];
            }
        }
    }
}
