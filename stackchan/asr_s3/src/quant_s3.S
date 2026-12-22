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
