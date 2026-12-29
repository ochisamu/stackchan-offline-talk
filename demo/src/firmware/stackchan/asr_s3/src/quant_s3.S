// SPDX-License-Identifier: Apache-2.0
// K151 ASR only. Input rows are 16-byte aligned, 4 floats per group.
// Keep separate FP32 operations for the exact quantizer boundaries.
// a2 input, a3 output, a4 groups, a5 {min, inverse scale, offset}.
    .section .iram1,"ax"
    .macro quantize name, asym, lookup=0
    .align 4
    .global \name
    .type \name,@function
\name:
    entry a1,16
    lsi f4,a5,0
    lsi f5,a5,4
    lsi f6,a5,8
    loopnez a4,.Lend\@
        .if \lookup
        // a2 holds four 16-bit table indices. The C++ caller only takes
        // this path for rows that fit the SiLU table, including zero.
        l16ui a8,a2,0
        l16ui a9,a2,2
        l16ui a10,a2,4
        l16ui a11,a2,6
        addx4 a8,a8,a6
        addx4 a9,a9,a6
        addx4 a10,a10,a6
        addx4 a11,a11,a6
        lsi f0,a8,0
        lsi f1,a9,0
        lsi f2,a10,0
        lsi f3,a11,0
        addi.n a2,a2,8
        .else
        ee.ldf.128.ip f3,f2,f1,f0,a2,16
        .endif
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
    quantize asr_quant_lut,1,1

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
#ifdef K151_FULL_Q3
// Expand 48 bytes to 128 three-bit weights, exactly as unpack_q3_tile.
// q0..2 are the three packed planes, q5..7 are masks 7, 3 and 4.
    .align 4
    .global asr_unpack3
    .type asr_unpack3,@function
asr_unpack3:
    entry a1,16
    movi a6,3
    movi a7,6
    movi a8,4
    movi a9,5
    ee.vld.128.ip q5,a5,16
    ee.vld.128.ip q6,a5,16
    ee.vld.128.ip q7,a5,16
    loopnez a4,.Lunpack3End
        wsr.sar a6
        ee.vld.128.ip q0,a2,16
        ee.vld.128.ip q1,a2,16
        ee.vld.128.ip q2,a2,16
        ee.andq q3,q0,q5
        ee.vsr.32 q4,q0
        ee.vst.128.ip q3,a3,16
        ee.andq q4,q4,q5
        ee.andq q3,q1,q5
        ee.vst.128.ip q4,a3,16
        ee.vsr.32 q4,q1
        ee.vst.128.ip q3,a3,16
        ee.andq q4,q4,q5
        ee.andq q3,q2,q5
        ee.vst.128.ip q4,a3,16
        ee.vsr.32 q4,q2
        ee.vst.128.ip q3,a3,16
        wsr.sar a7
        ee.andq q4,q4,q5
        ee.vsr.32 q0,q0
        ee.vsr.32 q1,q1
        ee.vst.128.ip q4,a3,16
        wsr.sar a8
        ee.andq q0,q0,q6
        ee.andq q1,q1,q6
        ee.vsr.32 q3,q2
        wsr.sar a9
        ee.andq q3,q3,q7
        ee.vsr.32 q4,q2
        ee.orq q0,q0,q3
        ee.andq q4,q4,q7
        ee.vst.128.ip q0,a3,16
        ee.orq q1,q1,q4
        ee.vst.128.ip q1,a3,16
.Lunpack3End:
    retw.n
#endif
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

// Dequantize an aligned 16-channel projection in groups of four.
// a2 integer dots, a3 {scale[16],min[16],bias[16],sum[16]},
// a4 {scale,scaled sum,midpoint,residual multiplier} per frame,
// a5 output, a6 frames, a7 output stride in bytes.
// Keep the same rounding points as matmul_q4_row_packed.
    .macro affine4 asym
        ee.ldf.128.ip f7,f6,f5,f4,a12,16
        l32i.n a8,a2,0
        l32i.n a9,a2,4
        l32i.n a10,a2,8
        l32i.n a11,a2,12
        mul.s f4,f12,f4
        mul.s f5,f12,f5
        mul.s f6,f12,f6
        mul.s f7,f12,f7
        float.s f0,a8,0
        float.s f1,a9,0
        float.s f2,a10,0
        float.s f3,a11,0
        ee.ldf.128.ip f11,f10,f9,f8,a13,16
        mul.s f0,f0,f4
        mul.s f1,f1,f5
        mul.s f2,f2,f6
        mul.s f3,f3,f7
        mul.s f8,f13,f8
        mul.s f9,f13,f9
        mul.s f10,f13,f10
        mul.s f11,f13,f11
        ee.ldf.128.ip f7,f6,f5,f4,a14,16
        add.s f0,f0,f8
        add.s f1,f1,f9
        add.s f2,f2,f10
        add.s f3,f3,f11
        .if \asym
            ee.ldf.128.ip f11,f10,f9,f8,a15,16
            mul.s f8,f14,f8
            mul.s f9,f14,f9
            mul.s f10,f14,f10
            mul.s f11,f14,f11
            add.s f0,f0,f8
            add.s f1,f1,f9
            add.s f2,f2,f10
            add.s f3,f3,f11
        .endif
    .endm
    .macro affine16 name, residual, asym
    .align 4
    .global \name
    .type \name,@function
\name:
    entry a1,16
    addi a7,a7,-64
.Lframe\@:
    ee.ldf.128.ip f15,f14,f13,f12,a4,16
    mov.n a12,a3
    addi a13,a3,64
    addi a14,a13,64
    .if \asym
        addi a15,a14,64
    .endif
    movi a8,4
    loopnez a8,.LaffineEnd\@
        affine4 \asym
        add.s f0,f0,f4
        add.s f1,f1,f5
        add.s f2,f2,f6
        add.s f3,f3,f7
        .if \residual
            ee.ldf.128.ip f11,f10,f9,f8,a5,0
            .irp r,0,1,2,3
                mul.s f\r,f\r,f15
            .endr
            add.s f0,f8,f0
            add.s f1,f9,f1
            add.s f2,f10,f2
            add.s f3,f11,f3
        .endif
        addi a2,a2,16
        ee.stf.128.ip f3,f2,f1,f0,a5,16
.LaffineEnd\@:
    add.n a5,a5,a7
    addi.n a6,a6,-1
    beqz a6,.LaffineDone\@
    j .Lframe\@
.LaffineDone\@:
    retw.n
    .endm
    affine16 asr_project16,0,0
    affine16 asr_add16,1,0
    affine16 asr_add_mid16,1,1

// Common case of the FF expansion: all 16 values are in (-12,12).
// a2 dots, a3 channel parameters, a4 row parameters including extrema,
// a5 SiLU table, a6 table indices. If any lane is outside the table,
// leave the extrema untouched and let C++ redo this group with spills.
    .align 4
    .global asr_silu16
    .type asr_silu16,@function
asr_silu16:
    entry a1,16
    ee.ldf.128.ip f15,f14,f13,f12,a4,0
    mov.n a12,a3
    addi a13,a3,64
    addi a14,a13,64
    movi a7,4
.LsiluGroup:
    affine4 0
    add.s f0,f0,f4
    add.s f1,f1,f5
    add.s f2,f2,f6
    add.s f3,f3,f7
    lsi f4,a4,16
    lsi f5,a4,20
    lsi f6,a4,24
    abs.s f8,f0
    abs.s f9,f1
    abs.s f10,f2
    abs.s f11,f3
    ole.s b0,f4,f8
    ole.s b1,f4,f9
    ole.s b2,f4,f10
    ole.s b3,f4,f11
    bt b0,.LsiluMiss
    bt b1,.LsiluMiss
    bt b2,.LsiluMiss
    bt b3,.LsiluMiss
    .irp i,0,1,2,3
        add.s f\i,f\i,f4
    .endr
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
    s16i a8,a6,0
    s16i a9,a6,2
    s16i a10,a6,4
    s16i a11,a6,6
    addx4 a8,a8,a5
    addx4 a9,a9,a5
    addx4 a10,a10,a5
    addx4 a11,a11,a5
    lsi f0,a8,0
    lsi f1,a9,0
    lsi f2,a10,0
    lsi f3,a11,0
    .irp i,0,1,2,3
        olt.s b0,f\i,f14
        olt.s b1,f15,f\i
        movt.s f14,f\i,b0
        movt.s f15,f\i,b1
    .endr
    addi a2,a2,16
    addi.n a6,a6,8
    addi.n a7,a7,-1
    beqz a7,.LsiluOK
    j .LsiluGroup
.LsiluMiss:
    movi a2,0
    retw.n
.LsiluOK:
    ssi f14,a4,8
    ssi f15,a4,12
    movi a2,1
    retw.n

// A full K151 layer-norm row has 64 groups of four floats.
// Keep four independent sums and the original pairwise reduction.
// a2 input, a3 centered row, a4 output variance before epsilon.
    .macro reduce256
        add.s f0,f0,f1
        add.s f2,f2,f3
        add.s f0,f0,f2
        mul.s f0,f0,f12
    .endm
    .align 4
    .global asr_center256
    .type asr_center256,@function
asr_center256:
    entry a1,16
    movi a5,1
    float.s f12,a5,8
    movi a6,64
    mov.n a7,a2
    movi a5,0
    .irp r,0,1,2,3
        wfr f\r,a5
    .endr
    loopnez a6,.LsumEnd
        ee.ldf.128.ip f7,f6,f5,f4,a7,16
        add.s f0,f0,f4
        add.s f1,f1,f5
        add.s f2,f2,f6
        add.s f3,f3,f7
.LsumEnd:
    reduce256
    mov.s f13,f0
    .irp r,0,1,2,3
        wfr f\r,a5
    .endr
    loopnez a6,.LvarEnd
        ee.ldf.128.ip f7,f6,f5,f4,a2,16
        .irp r,4,5,6,7
            sub.s f\r,f\r,f13
        .endr
        ee.stf.128.ip f7,f6,f5,f4,a3,16
        .irp r,4,5,6,7
            mul.s f\r,f\r,f\r
        .endr
        add.s f0,f0,f4
        add.s f1,f1,f5
        add.s f2,f2,f6
        add.s f3,f3,f7
.LvarEnd:
    reduce256
    ssi f0,a4,0
    retw.n

// a2 centered row (in place), a3 weights, a4 bias, a5 inverse std.
    .align 4
    .global asr_norm256
    .type asr_norm256,@function
asr_norm256:
    entry a1,16
    lsi f12,a5,0
    movi a6,64
    loopnez a6,.LnormEnd
        ee.ldf.128.ip f3,f2,f1,f0,a2,0
        .irp r,0,1,2,3
            mul.s f\r,f\r,f12
        .endr
        ee.ldf.128.ip f7,f6,f5,f4,a3,16
        mul.s f0,f0,f4
        mul.s f1,f1,f5
        mul.s f2,f2,f6
        mul.s f3,f3,f7
        ee.ldf.128.ip f11,f10,f9,f8,a4,16
        add.s f0,f0,f8
        add.s f1,f1,f9
        add.s f2,f2,f10
        add.s f3,f3,f11
        ee.stf.128.ip f3,f2,f1,f0,a2,16
.LnormEnd:
    retw.n

// Depthwise convolution. A contiguous run of taps, 256 channels per
// tap. Eight accumulators stay in registers. No fused rounding.
// a2 accumulated bias, a3 inputs, a4 transposed weights, a5 tap count.
    .align 4
    .global asr_dw256
    .type asr_dw256,@function
asr_dw256:
    entry a1,16
    movi a6,32
    movi a7,1008
.Lchannels:
    mov.n a8,a3
    mov.n a9,a4
    mov.n a10,a2
    ee.ldf.128.ip f3,f2,f1,f0,a10,16
    ee.ldf.128.ip f7,f6,f5,f4,a10,16
    loopnez a5,.LtapsEnd
        ee.ldf.128.ip f11,f10,f9,f8,a8,16
        ee.ldf.128.ip f15,f14,f13,f12,a9,16
        mul.s f8,f8,f12
        mul.s f9,f9,f13
        mul.s f10,f10,f14
        mul.s f11,f11,f15
        add.s f0,f0,f8
        add.s f1,f1,f9
        add.s f2,f2,f10
        add.s f3,f3,f11
        ee.ldf.128.xp f11,f10,f9,f8,a8,a7
        ee.ldf.128.xp f15,f14,f13,f12,a9,a7
        mul.s f8,f8,f12
        mul.s f9,f9,f13
        mul.s f10,f10,f14
        mul.s f11,f11,f15
        add.s f4,f4,f8
        add.s f5,f5,f9
        add.s f6,f6,f10
        add.s f7,f7,f11
.LtapsEnd:
    ee.stf.128.ip f3,f2,f1,f0,a2,16
    ee.stf.128.ip f7,f6,f5,f4,a2,16
    addi a3,a3,32
    addi a4,a4,32
    addi.n a6,a6,-1
    beqz a6,.LdwDone
    j .Lchannels
.LdwDone:
    retw.n

// Four GELU interpolations. a2 input, a3 output (may be the same),
// a4 groups, a5 lookup table. Preserve the two saturation branches:
// use the exact zero at index 1024 outside the table, then restore x
// for x >= 8. The final interval has a duplicate upper endpoint.
    .align 4
    .global asr_gelu
    .type asr_gelu,@function
asr_gelu:
    entry a1,16
    movi a6,8
    float.s f12,a6,0
    neg.s f13,f12
    movi a6,128
    float.s f14,a6,0
    movi a6,0
    wfr f15,a6
.Lgelu:
    ee.ldf.128.ip f3,f2,f1,f0,a2,16
    .irp i,0,1,2,3
        ole.s b\i,f12,f\i
    .endr
    .macro cutoff x, tmp, upper, lower
        ole.s \lower,\x,f13
        mov.s \tmp,\x
        movt.s \tmp,f15,\upper
        movt.s \tmp,f15,\lower
    .endm
    cutoff f0,f4,b0,b4
    cutoff f1,f5,b1,b5
    cutoff f2,f6,b2,b6
    cutoff f3,f7,b3,b7
    .irp i,4,5,6,7
        add.s f\i,f\i,f12
    .endr
    .irp i,4,5,6,7
        mul.s f\i,f\i,f14
    .endr
    trunc.s a8,f4,0
    trunc.s a9,f5,0
    trunc.s a10,f6,0
    trunc.s a11,f7,0
    float.s f8,a8,0
    float.s f9,a9,0
    float.s f10,a10,0
    float.s f11,a11,0
    addx4 a8,a8,a5
    addx4 a9,a9,a5
    addx4 a10,a10,a5
    addx4 a11,a11,a5
    sub.s f4,f4,f8
    sub.s f5,f5,f9
    sub.s f6,f6,f10
    sub.s f7,f7,f11
    lsi f8,a8,0
    lsi f9,a9,0
    lsi f10,a10,0
    lsi f11,a11,0
    // The caller guarantees a2 is aligned. Reload x for the high tail.
    lsi f0,a8,4
    lsi f1,a9,4
    lsi f2,a10,4
    lsi f3,a11,4
    sub.s f0,f0,f8
    sub.s f1,f1,f9
    sub.s f2,f2,f10
    sub.s f3,f3,f11
    mul.s f0,f4,f0
    mul.s f1,f5,f1
    mul.s f2,f6,f2
    mul.s f3,f7,f3
    add.s f0,f8,f0
    add.s f1,f9,f1
    add.s f2,f10,f2
    add.s f3,f11,f3
    addi a7,a2,-16
    ee.ldf.128.ip f7,f6,f5,f4,a7,0
    movt.s f0,f4,b0
    movt.s f1,f5,b1
    movt.s f2,f6,b2
    movt.s f3,f7,b3
    ee.stf.128.ip f3,f2,f1,f0,a3,16
    addi.n a4,a4,-1
    beqz a4,.LgeluEnd
    j .Lgelu
.LgeluEnd:
    retw.n
