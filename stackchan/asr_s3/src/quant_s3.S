// SPDX-License-Identifier: Apache-2.0
// K151 ASR only. Input rows are 16-byte aligned, 4 floats per group.
// Keep separate FP32 operations for the exact quantizer boundaries.
// a2 input, a3 output, a4 groups, a5 {min, inverse scale, offset}.
    .section .iram1,"ax"
    .macro quantize name, asym
    .align 4
    .global \name
    .type \name,@function
\name:
    entry a1,16
    lsi f4,a5,0
    lsi f5,a5,4
    lsi f6,a5,8
    loopnez a4,.Lend\@
        ee.ldf.128.ip f3,f2,f1,f0,a2,16
        .if \asym
        .irp i,0,1,2,3
        sub.s f\i,f\i,f4
        .endr
        .endif
        .irp i,0,1,2,3
        mul.s f\i,f\i,f5
        .endr
        .irp i,0,1,2,3
        add.s f\i,f\i,f6
        .endr
        trunc.s a8,f0,0
        trunc.s a9,f1,0
        trunc.s a10,f2,0
        trunc.s a11,f3,0
        .irp i,8,9,10,11
        addi a\i,a\i,-127
        .endr
        s8i a8,a3,0
        s8i a9,a3,1
        s8i a10,a3,2
        s8i a11,a3,3
        addi.n a3,a3,4
.Lend\@:
    retw.n
    .endm
    quantize asr_quant_sym,0
    quantize asr_quant_asym,1

// Expand 16 bytes into 32 unsigned nibble values. Interleave the low
// and high halves in 32-bit groups to match the K151 row layout.
// a2 packed weights, a3 destination, a4 vector count, a5 nibble mask.
    .align 4
    .global asr_unpack
    .type asr_unpack,@function
asr_unpack:
    entry a1,16
    movi a6,4
    wsr.sar a6
    ee.vld.128.ip q7,a5,0
    loopnez a4,.LunpackEnd
        ee.vld.128.ip q0,a2,16
        ee.andq q1,q0,q7
        ee.vsr.32 q2,q0
        ee.andq q2,q2,q7
        ee.vzip.32 q1,q2
        ee.vst.128.ip q1,a3,16
        ee.vst.128.ip q2,a3,16
.LunpackEnd:
    retw.n
// Four output channels of a 3x3 filter at once. Inputs are 9 mel
// samples, weights are packed as [32,9,4]. Separate mul and add.
    .align 4
    .global asr_conv1
    .type asr_conv1,@function
asr_conv1:
    entry a1,16
    movi a6,32
.Lfilter:
    ee.ldf.128.ip f3,f2,f1,f0,a4,16
    .irp offset,0,4,8,12,16,20,24,28,32
        lsi f8,a2,\offset
        ee.ldf.128.ip f7,f6,f5,f4,a3,16
        mul.s f4,f4,f8
        mul.s f5,f5,f8
        mul.s f6,f6,f8
        mul.s f7,f7,f8
        add.s f0,f0,f4
        add.s f1,f1,f5
        add.s f2,f2,f6
        add.s f3,f3,f7
    .endr
    ee.stf.128.ip f3,f2,f1,f0,a5,16
    addi.n a6,a6,-1
    beqz a6,.Lfilterend
    j .Lfilter
.Lfilterend:
    retw.n
