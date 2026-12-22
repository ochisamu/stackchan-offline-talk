// Xtensa S3, one activation vector times a tile of aligned weight rows.
// Calling convention: activation, row data, width, row count, output.
// Each dot product fits ACCX since 1024 * 16000^2 < 2^39.
    .section .iram1,"ax"
// On K151, repeated dual-core streaming runs gave saturated int8 sums
// and faults at fused MAC/load instructions. Read the next row only
// after consuming the current vector. Keep the 16-bit TTS path intact.
    .macro macLoad kind, x, bank
#ifdef K151_ENC_PREVIEW
    .ifc \kind,s8
        ee.vmulas.s8.accx \x,\bank
        ee.vld.128.ip \bank,a3,16
        .exitm
    .endif
#endif
        ee.vmulas.\kind\().accx.ld.ip \bank,a3,16,\x,\bank
    .endm

// For wide projections, the first four 128-bit vectors stay
// in registers across output rows. The penultimate and final MACs
// also load the next row except at the end of the tile.
// Unroll the middle pairs for 192 inputs and 256 signed halfwords.
// With repeats=0, a4 counts middle pairs for the hardware loop instead.
    .macro wideBody kind, repeats
        macLoad \kind, q0, q4
        macLoad \kind, q1, q5
        macLoad \kind, q2, q4
        ee.vld.128.ip q6,a8,16
        macLoad \kind, q3, q5
        ee.vld.128.ip q7,a8,16
        .if \repeats
        .set .Lpairs\@, \repeats
        .else
        .set .Lpairs\@, 1
        loopnez a4,.Ltail\@
        .endif
        .rept .Lpairs\@
        macLoad \kind, q6, q4
        ee.vld.128.ip q6,a8,16
        macLoad \kind, q7, q5
        ee.vld.128.ip q7,a8,16
        .endr
.Ltail\@:
    .endm

    .macro finishDot kind
        .ifc \kind,s16
            rur.accx_0 a9
            rur.accx_1 a10
            src a9,a10,a9
        .else
            ee.srs.accx a9,a7,0
        .endif
        s32i.n a9,a6,0
        addi.n a6,a6,4
    .endm

    .macro dotWide kind, repeats
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a2,16
    ee.vld.128.ip q2,a2,16
    ee.vld.128.ip q3,a2,16
    ee.vld.128.ip q4,a3,16
    ee.vld.128.ip q5,a3,16
    addi.n a5,a5,-1
    .if \repeats
        loopnez a5,.Lfinal\@
    .else
        beqz a5,.Lfinal\@
.Lmore\@:
    .endif
        mov.n a8,a2
        ee.zero.accx
        wideBody \kind,\repeats
        macLoad \kind, q6, q4
        macLoad \kind, q7, q5
        finishDot \kind
    .ifeq \repeats
        addi.n a5,a5,-1
        bnez a5,.Lmore\@
    .endif
.Lfinal\@:
    // Peel the final row to avoid any load beyond the weight bank.
    mov.n a8,a2
    ee.zero.accx
    wideBody \kind,\repeats
    ee.vmulas.\kind\().accx q6,q4
    ee.vmulas.\kind\().accx q7,q5
    finishDot \kind
    retw.n
    .endm

    .align 4
    .global chibi_dot16_tile
    .type chibi_dot16_tile,@function
chibi_dot16_tile:
    entry a1,16
    bgei a5,1,.L16start
    retw.n
.L16start:
    ssai 7
    movi a8,192
    bne a4,a8,.L16generic
    dotWide s16, 9
.L16generic:
    movi a8,256
    bne a4,a8,.L16other
    dotWide s16, 13
.L16other:
    // Larger rows are too large to fully unroll.
    // Consume four vectors up front and leave two for the final MACs.
    blti a4,64,.L16small
    srli a4,a4,4
    addi.n a4,a4,-3
    dotWide s16, 0
.L16small:
    srli a4,a4,4
    addi a4,a4,-1
.Lrow:
    mov.n a8,a2
    ee.zero.accx
    ee.vld.128.ip q0,a8,16
    ee.vld.128.ip q1,a3,16
    // Width is a multiple of 32. Alternate register pairs to leave time
    // for loads to complete and never read beyond the last element.
    ee.vld.128.ip q2,a8,16
    ee.vld.128.ip q3,a3,16
    loopnez a4,.Llast
        ee.vmulas.s16.accx.ld.ip q1,a3,16,q0,q1
        ee.vld.128.ip q0,a8,16
        ee.vmulas.s16.accx.ld.ip q3,a3,16,q2,q3
        ee.vld.128.ip q2,a8,16
.Llast:
    ee.vmulas.s16.accx q0,q1
    ee.vmulas.s16.accx q2,q3
    rur.accx_0 a9
    rur.accx_1 a10
    // Extract bits 7..38 without rounding.
    src a9,a10,a9
    s32i.n a9,a6,0
    addi.n a6,a6,4
    addi.n a5,a5,-1
    bnez a5,.Lrow
    retw.n

// Contiguous aligned rows of an attention head. Preserve the four partial
// sums and their reduction order used by dsps_dotprod_f32_aes3.
// a2: input, a3: rows, a4: stride in floats (multiple of 4), a5: count,
// a6: contiguous output, a7: pointer to the scalar applied after reduction.
    .align 4
    .global chibi_attention_tile
    .type chibi_attention_tile,@function
chibi_attention_tile:
    entry a1,16
    slli a10,a4,2
    srli a4,a4,2
    addi a4,a4,-1
    // Two adjacent outputs share a query load. Each still has four
    // independent accumulators, reduced in the same order as a single row.
    blti a5,2,.Lsingle
.Lpair:
    mov.n a8,a2
    add.n a9,a3,a10
    ee.ldf.128.ip f11,f10,f9,f8,a8,16
    ee.ldf.128.ip f15,f14,f13,f12,a3,16
    mul.s f0,f8,f12
    mul.s f1,f9,f13
    mul.s f2,f10,f14
    mul.s f3,f11,f15
    ee.ldf.128.ip f15,f14,f13,f12,a9,16
    mul.s f4,f8,f12
    mul.s f5,f9,f13
    mul.s f6,f10,f14
    mul.s f7,f11,f15
    loopnez a4,.Lreduce
        ee.ldf.128.ip f11,f10,f9,f8,a8,16
        ee.ldf.128.ip f15,f14,f13,f12,a3,16
        madd.s f0,f8,f12
        madd.s f1,f9,f13
        madd.s f2,f10,f14
        madd.s f3,f11,f15
        ee.ldf.128.ip f15,f14,f13,f12,a9,16
        madd.s f4,f8,f12
        madd.s f5,f9,f13
        madd.s f6,f10,f14
        madd.s f7,f11,f15
.Lreduce:
    add.s f0,f0,f1
    add.s f4,f4,f5
    lsi f15,a7,0
    add.s f0,f0,f2
    add.s f4,f4,f6
    mov.n a3,a9
    add.s f0,f0,f3
    add.s f4,f4,f7
    addi.n a5,a5,-2
    mul.s f0,f0,f15
    mul.s f4,f4,f15
    ssi f0,a6,0
    ssi f4,a6,4
    addi.n a6,a6,8
    bgei a5,2,.Lpair
    beqz a5,.Ldone
.Lsingle:
    lsi f15,a7,0
    mov.n a8,a2
    ee.ldf.128.ip f11,f10,f9,f8,a8,16
    ee.ldf.128.ip f7,f6,f5,f4,a3,16
    // Seed all four accumulators directly from the first group.
    mul.s f0,f4,f8
    mul.s f1,f5,f9
    mul.s f2,f6,f10
    mul.s f3,f7,f11
    loopnez a4,.Lsum
        ee.ldf.128.ip f11,f10,f9,f8,a8,16
        ee.ldf.128.ip f7,f6,f5,f4,a3,16
        madd.s f0,f4,f8
        madd.s f1,f5,f9
        madd.s f2,f6,f10
        madd.s f3,f7,f11
.Lsum:
    add.s f0,f0,f1
    add.s f0,f0,f2
    add.s f0,f0,f3
    mul.s f0,f0,f15
    ssi f0,a6,0
.Ldone:
    retw.n

// Softmax numerator and sum. a2: 8-byte aligned padded scores, a3: number of pairs,
// a4: peak (overwritten with sum), a5: aligned constants. Interleave
// two independent polynomials, then add to the sum in input order.
    .align 4
    .global chibi_softmax
    .type chibi_softmax,@function
chibi_softmax:
    entry a1,16
    lsi f2,a4,0
    const.s f3,0
    ee.ldf.128.ip f7,f6,f5,f4,a5,16
    movi a9,127
    movi a10,0xc2000000
    wfr f14,a10
    const.s f15,0
    loopnez a3,.Lsoftend
        ee.ldf.64.ip f1,f0,a2,0
        mov.n a6,a5
        sub.s f0,f0,f2
        sub.s f1,f1,f2
        olt.s b0,f0,f14
        olt.s b1,f1,f14
        movt.s f0,f15,b0
        movt.s f1,f15,b1
        mul.s f8,f0,f4
        mul.s f9,f1,f4
        trunc.s a7,f8,0
        trunc.s a8,f9,0
        float.s f8,a7,0
        float.s f9,a8,0
        sub a7,a9,a7
        sub a8,a9,a8
        madd.s f0,f8,f5
        madd.s f1,f9,f5
        slli a7,a7,23
        slli a8,a8,23
        // q = round(t * inv). Recover t - 5040*q with a single
        // rounding, then correct q. See chibi_softmax_test.cpp.
        mul.s f8,f0,f6
        mul.s f9,f1,f6
        mov.s f10,f0
        mov.s f11,f1
        madd.s f10,f8,f7
        madd.s f11,f9,f7
        madd.s f8,f10,f6
        madd.s f9,f11,f6
        ee.ldf.128.ip f13,f12,f11,f10,a6,16
        add.s f10,f10,f8
        add.s f11,f11,f9
        madd.s f12,f0,f10
        madd.s f13,f1,f11
        ee.ldf.128.ip f11,f10,f9,f8,a6,16
        madd.s f8,f0,f12
        madd.s f9,f1,f13
        madd.s f10,f0,f8
        madd.s f11,f1,f9
        ee.ldf.128.ip f9,f8,f13,f12,a6,16
        madd.s f12,f0,f10
        madd.s f13,f1,f11
        mov.s f10,f8
        mov.s f11,f9
        madd.s f8,f0,f12
        madd.s f9,f1,f13
        wfr f12,a7
        wfr f13,a8
        madd.s f10,f0,f8
        madd.s f11,f1,f9
        movt.s f12,f15,b0
        movt.s f13,f15,b1
        mul.s f10,f10,f12
        mul.s f11,f11,f13
        add.s f3,f3,f10
        ee.stf.64.ip f11,f10,a2,8
        add.s f3,f3,f11
.Lsoftend:
    ssi f3,a4,0
    retw.n

// Q4_1 x signed A8 in groups of 32. Each aligned record is 32 signed
// bytes, a scale, an unrounded input sum or weight minimum, and padding.
// a2 = input, a3 = weights, a4 = blocks, a5 = rows, a6 = output, a7 = bias.
    .align 4
    .global chibi_block8_tile
    .type chibi_block8_tile,@function
chibi_block8_tile:
    entry a1,16
    movi.n a9,0
.Lb8row:
    mov.n a8,a2
    lsi f0,a7,0
    loopnez a4,.Lb8end
        ee.zero.accx
        lsi f1,a8,32
        lsi f2,a3,32
        ee.vld.128.ip q0,a8,16
        ee.vld.128.ip q1,a3,16
        ee.vld.128.ip q2,a8,16
        ee.vld.128.ip q3,a3,16
        mul.s f1,f1,f2
        ee.vmulas.s8.accx q0,q1
        ee.vmulas.s8.accx q2,q3
        lsi f3,a8,4
        lsi f4,a3,4
        ee.srs.accx a10,a9,0
        float.s f5,a10,0
        mul.s f3,f3,f4
        mul.s f1,f1,f5
        addi a8,a8,16
        add.s f0,f0,f1
        addi a3,a3,16
        add.s f0,f0,f3
.Lb8end:
    ssi f0,a6,0
    addi.n a7,a7,4
    addi.n a6,a6,4
    addi.n a5,a5,-1
    bnez a5,.Lb8row
    retw.n

// One scale for the entire row. Maximum sum is 1024*127*127.
    .align 4
    .global chibi_dot8_tile
    .type chibi_dot8_tile,@function
chibi_dot8_tile:
    entry a1,16
    bgei a5,1,.L8start
    retw.n
.L8start:
    movi.n a7,0
    movi a8,192
    bne a4,a8,.L8generic
    dotWide s8, 3
.L8generic:
    blti a4,128,.L8small
    srli a4,a4,5
    addi.n a4,a4,-3
    dotWide s8, 0
.L8small:
    srli a4,a4,5
    addi.n a4,a4,-1
.L8row:
    mov.n a8,a2
    ee.zero.accx
    ee.vld.128.ip q0,a8,16
    ee.vld.128.ip q1,a3,16
    ee.vld.128.ip q2,a8,16
    ee.vld.128.ip q3,a3,16
    loopnez a4,.L8last
        macLoad s8, q0, q1
        ee.vld.128.ip q0,a8,16
        macLoad s8, q2, q3
        ee.vld.128.ip q2,a8,16
.L8last:
    ee.vmulas.s8.accx q0,q1
    ee.vmulas.s8.accx q2,q3
    ee.srs.accx a9,a7,0
    s32i.n a9,a6,0
    addi.n a6,a6,4
    addi.n a5,a5,-1
    bnez a5,.L8row
    retw.n

#ifdef K151_CHIBI_ASR
// ASR-only specializations of chibi_dot8_tile. The 256-wide projection
// has 16 signed vector MACs per row: four held, five pairs, two final.
    .align 4
    .global asr_dot256
    .type asr_dot256,@function
asr_dot256:
    entry a1,16
    movi.n a7,0
    dotWide s8, 5

// Each attention query fits entirely in q0..q3. The two weight loads
// at the end of a non-final row start the next one.
    .align 4
    .global asr_dot64
    .type asr_dot64,@function
asr_dot64:
    entry a1,16
    movi.n a7,0
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a2,16
    ee.vld.128.ip q2,a2,16
    ee.vld.128.ip q3,a2,16
    ee.vld.128.ip q4,a3,16
    ee.vld.128.ip q5,a3,16
    addi.n a5,a5,-1
    loopnez a5,.Lasr64last
        ee.zero.accx
        macLoad s8, q0, q4
        macLoad s8, q1, q5
        macLoad s8, q2, q4
        macLoad s8, q3, q5
        finishDot s8
.Lasr64last:
    ee.zero.accx
    ee.vmulas.s8.accx.ld.ip q4,a3,16,q0,q4
    ee.vmulas.s8.accx.ld.ip q5,a3,16,q1,q5
    ee.vmulas.s8.accx q2,q4
    ee.vmulas.s8.accx q3,q5
    finishDot s8
    retw.n
#endif

// Accumulate one depthwise tap across 192 channels. The caller retains
// the original tap order and supplies 16-byte aligned buffers.
    .align 4
    .global chibi_tap
    .type chibi_tap,@function
chibi_tap:
    entry a1,16
    mov.n a5,a2
    movi a6,48
    loopnez a6,.Ltapend
        ee.ldf.128.ip f3,f2,f1,f0,a3,16
        ee.ldf.128.ip f7,f6,f5,f4,a4,16
        ee.ldf.128.ip f11,f10,f9,f8,a5,16
        madd.s f8,f0,f4
        madd.s f9,f1,f5
        madd.s f10,f2,f6
        madd.s f11,f3,f7
        ee.stf.128.ip f11,f10,f9,f8,a2,16
.Ltapend:
    retw.n

// Apply RoPE to 24 complex pairs. Match the scalar order: round the
// cosine product first, then add or subtract the fused sine product.
    .align 4
    .global chibi_rotate48
    .type chibi_rotate48,@function
chibi_rotate48:
    entry a1,16
    movi.n a5,12
    loopnez a5,.LrotEnd
        ee.ldf.128.ip f3,f2,f1,f0,a3,16
        ee.ldf.128.ip f7,f6,f5,f4,a4,16
        mul.s f8,f0,f4
        mul.s f9,f1,f4
        mul.s f10,f2,f6
        mul.s f11,f3,f6
        msub.s f8,f1,f5
        madd.s f9,f0,f5
        msub.s f10,f3,f7
        madd.s f11,f2,f7
        ee.stf.128.ip f11,f10,f9,f8,a2,16
.LrotEnd:
    retw.n

// Absolute maximum for quantization. For non-negative IEEE floats the
// unsigned bit order matches float order. Drop the sign by doubling and
// restore the exponent position only once after the entire reduction.
// a2: floats (word aligned), a3: groups of 8, a4: lower bound bits.
    .align 4
    .global chibi_abs_peak
    .type chibi_abs_peak,@function
chibi_abs_peak:
    entry a1,16
    add.n a4,a4,a4
    loopnez a3,.LabsEnd
        .irp off,0,16
        l32i.n a8,a2,\off
        l32i.n a9,a2,\off+4
        l32i.n a10,a2,\off+8
        l32i.n a11,a2,\off+12
        add.n a8,a8,a8
        add.n a9,a9,a9
        add.n a10,a10,a10
        add.n a11,a11,a11
        maxu a8,a8,a9
        maxu a10,a10,a11
        maxu a4,a4,a8
        maxu a4,a4,a10
        .endr
        addi a2,a2,32
.LabsEnd:
    srli a2,a4,1
    retw.n

// Maximum of an aligned, unpadded prefix of the attention scores.
    .align 4
    .global chibi_peak
    .type chibi_peak,@function
chibi_peak:
    entry a1,16
    ee.ldf.128.ip f3,f2,f1,f0,a2,16
    addi.n a3,a3,-1
    loopnez a3,.LpeakEnd
        ee.ldf.128.ip f7,f6,f5,f4,a2,16
        olt.s b0,f0,f4
        olt.s b1,f1,f5
        olt.s b2,f2,f6
        olt.s b3,f3,f7
        movt.s f0,f4,b0
        movt.s f1,f5,b1
        movt.s f2,f6,b2
        movt.s f3,f7,b3
.LpeakEnd:
    olt.s b0,f0,f1
    olt.s b1,f2,f3
    movt.s f0,f1,b0
    movt.s f2,f3,b1
    olt.s b0,f0,f2
    movt.s f0,f2,b0
    rfr a2,f0
    retw.n

// Zip two rows in pairs of floats. The first half holds lanes 0,1 of
// each group of four, and the second holds lanes 2,3. a5 = width/4.
    .align 4
    .global chibi_zip
    .type chibi_zip,@function
chibi_zip:
    entry a1,16
    addx8 a6,a5,a2
    addx8 a6,a5,a6
    loopnez a5,.LzipEnd
        ee.ldf.128.ip f3,f2,f1,f0,a3,16
        ee.ldf.128.ip f7,f6,f5,f4,a4,16
        ee.stf.128.ip f5,f4,f1,f0,a2,16
        ee.stf.128.ip f7,f6,f3,f2,a6,16
.LzipEnd:
    retw.n

// Two queries A,B by two columns C,D. Each pass streams two of the
// original four lanes for AC, AD, BC and BD. Each float loaded serves
// two products, with the original order within every accumulator.
    .macro outer2 op
        ee.ldf.128.ip f11,f10,f9,f8,a8,16
        ee.ldf.128.ip f15,f14,f13,f12,a3,16
        \op f0,f8,f12
        \op f1,f9,f13
        \op f2,f8,f14
        \op f3,f9,f15
        \op f4,f10,f12
        \op f5,f11,f13
        \op f6,f10,f14
        \op f7,f11,f15
    .endm

// Q.K always has 12 groups of four. Keep the same reductions for
// the variable-width value product and the unrolled 48-channel path.
    .macro dotPairs label,fixed
\label:
    mov.n a8,a2
    mov.n a11,a1
    outer2 mul.s
    .if \fixed
        .rept 11
            outer2 madd.s
        .endr
    .else
    loopnez a4,.LfirstHalf\@
        outer2 madd.s
.LfirstHalf\@:
    .endif
    add.s f0,f0,f1
    add.s f2,f2,f3
    add.s f4,f4,f5
    add.s f6,f6,f7
    ee.stf.128.ip f6,f4,f2,f0,a11,0
    outer2 mul.s
    .if \fixed
        .rept 11
            outer2 madd.s
        .endr
    .else
    loopnez a4,.LsecondHalf\@
        outer2 madd.s
.LsecondHalf\@:
    .endif
    ee.ldf.128.ip f11,f10,f9,f8,a11,0
    add.s f8,f8,f0
    add.s f9,f9,f2
    add.s f10,f10,f4
    add.s f11,f11,f6
    lsi f12,a7,0
    add.s f8,f8,f1
    add.s f9,f9,f3
    add.s f10,f10,f5
    add.s f11,f11,f7
    lsi f13,a7,4
    mul.s f8,f8,f12
    mul.s f9,f9,f12
    mul.s f10,f10,f13
    mul.s f11,f11,f13
    addi.n a5,a5,-1
    ee.stf.64.ip f9,f8,a9,8
    ee.stf.64.ip f11,f10,a10,8
    bnez a5,\label
    retw.n
    .endm

// a2: zipped queries, a3: zipped columns, a4: width/4, a5: column pairs,
// a6: pointers to the two output rows, a7: two post-reduction scales.
    .align 4
    .global chibi_dot2x2
    .type chibi_dot2x2,@function
chibi_dot2x2:
    entry a1,32
    l32i.n a9,a6,0
    l32i.n a10,a6,4
    addi.n a4,a4,-1
    movi.n a11,11
    beq a4,a11,.Lq48
    dotPairs .Lquad,0
    .align 4
    dotPairs .Lq48,1

// Transpose and zip a pair of 48-channel value rows directly into SRAM.
// a2: first output, a3/a4: inputs, a5: byte stride between column pairs.
    .align 4
    .global chibi_zip_values48
    .type chibi_zip_values48,@function
chibi_zip_values48:
    entry a1,16
    movi.n a6,12
    loopnez a6,.LvaluesEnd
        ee.ldf.128.ip f3,f2,f1,f0,a3,16
        ee.ldf.128.ip f7,f6,f5,f4,a4,16
        ee.stf.128.xp f5,f1,f4,f0,a2,a5
        ee.stf.128.xp f7,f3,f6,f2,a2,a5
.LvaluesEnd:
    retw.n

// Rotate two 48-wide rows directly into the layout consumed by outer2.
// a2: destination, a3/a4: rows, a5/a6: corresponding phase vectors.
    .align 4
    .global chibi_rotate_pair48
    .type chibi_rotate_pair48,@function
chibi_rotate_pair48:
    entry a1,16
    movi.n a7,12
    addi a8,a2,96
    addi a8,a8,96
    loopnez a7,.LrotPairEnd
        ee.ldf.128.ip f3,f2,f1,f0,a3,16
        ee.ldf.128.ip f7,f6,f5,f4,a5,16
        mul.s f8,f0,f4
        mul.s f9,f1,f4
        mul.s f10,f2,f6
        mul.s f11,f3,f6
        msub.s f8,f1,f5
        madd.s f9,f0,f5
        msub.s f10,f3,f7
        madd.s f11,f2,f7
        ee.ldf.128.ip f3,f2,f1,f0,a4,16
        ee.ldf.128.ip f7,f6,f5,f4,a6,16
        mul.s f12,f0,f4
        mul.s f13,f1,f4
        mul.s f14,f2,f6
        mul.s f15,f3,f6
        msub.s f12,f1,f5
        madd.s f13,f0,f5
        msub.s f14,f3,f7
        madd.s f15,f2,f7
        ee.stf.128.ip f13,f12,f9,f8,a2,16
        ee.stf.128.ip f15,f14,f11,f10,a8,16
.LrotPairEnd:
    retw.n

// Copy one aligned speech row and sum in input order. Return the bits
// through a2 to match the integer ABI used by chibi_peak.
    .align 4
    .global chibi_copy_sum
    .type chibi_copy_sum,@function
chibi_copy_sum:
    entry a1,16
    const.s f4,0
    loopnez a4,.Lsum192End
        ee.ldf.128.ip f3,f2,f1,f0,a3,16
        add.s f4,f4,f0
        add.s f4,f4,f1
        ee.stf.128.ip f3,f2,f1,f0,a2,16
        add.s f4,f4,f2
        add.s f4,f4,f3
.Lsum192End:
    rfr a2,f4
    retw.n

// Center the SRAM copy in place. The following pass consumes exactly
// these rounded differences, without another subtraction.
    .align 4
    .global chibi_center
    .type chibi_center,@function
chibi_center:
    entry a1,16
    lsi f5,a3,0
    mov.n a6,a2
    const.s f4,0
    loopnez a4,.LvarEnd
        ee.ldf.128.ip f3,f2,f1,f0,a2,16
        sub.s f0,f0,f5
        sub.s f1,f1,f5
        sub.s f2,f2,f5
        sub.s f3,f3,f5
        madd.s f4,f0,f0
        madd.s f4,f1,f1
        ee.stf.128.ip f3,f2,f1,f0,a6,16
        madd.s f4,f2,f2
        madd.s f4,f3,f3
.LvarEnd:
    rfr a2,f4
    retw.n

// row[i] = (centered[i] * inv) * scale[i] + offset[i]
    .align 4
    .global chibi_affine
    .type chibi_affine,@function
chibi_affine:
    entry a1,16
    lsi f12,a5,0
    mov.n a7,a2
    loopnez a6,.LaffineEnd
        ee.ldf.128.ip f3,f2,f1,f0,a2,16
        ee.ldf.128.ip f7,f6,f5,f4,a3,16
        mul.s f0,f0,f12
        mul.s f1,f1,f12
        mul.s f2,f2,f12
        mul.s f3,f3,f12
        ee.ldf.128.ip f11,f10,f9,f8,a4,16
        madd.s f8,f0,f4
        madd.s f9,f1,f5
        madd.s f10,f2,f6
        madd.s f11,f3,f7
        ee.stf.128.ip f11,f10,f9,f8,a7,16
.LaffineEnd:
    retw.n

// Expand four 3-bit codes. The stack holds the eight rounded halfwords.
// Group the independent loads to avoid load/use stalls.
    .macro q3four word, bit, off
        extui a12,\word,\bit,3
        extui a13,\word,\bit+3,3
        extui a14,\word,\bit+6,3
        extui a15,\word,\bit+9,3
        addx2 a12,a12,a1
        addx2 a13,a13,a1
        addx2 a14,a14,a1
        addx2 a15,a15,a1
        l16ui a12,a12,0
        l16ui a13,a13,0
        l16ui a14,a14,0
        l16ui a15,a15,0
        s16i a12,a3,\off
        s16i a13,a3,\off+2
        s16i a14,a3,\off+4
        s16i a15,a3,\off+6
    .endm

// The middle halfword straddles two little-endian 24-bit groups.
    .macro q3sixteen src, dst
        l16ui a8,a2,\src
        l16ui a9,a2,\src+2
        l16ui a10,a2,\src+4
        slli a11,a9,16
        or a8,a8,a11
        srli a9,a9,8
        slli a10,a10,8
        or a9,a9,a10
        q3four a8,0,\dst
        q3four a8,12,\dst+8
        q3four a9,0,\dst+16
        q3four a9,12,\dst+24
    .endm

// a2: Q3 blocks, a3: signed weights, a4: number of blocks, a5: factor,
// a6: Codebook, a7: FP32 levels 0..7. Preserve the fused scale + bias,
// then multiply by the row factor and round just once.
    .align 4
    .global chibi_q3_row
    .type chibi_q3_row,@function
chibi_q3_row:
    entry a1,32
    lsi f0,a5,0
    ee.ldf.128.ip f11,f10,f9,f8,a7,16
    ee.ldf.128.ip f15,f14,f13,f12,a7,16
    addmi a7,a6,1024
.Lq3:
    l8ui a8,a2,0
    l8ui a9,a2,1
    addx4 a8,a8,a6
    addx4 a9,a9,a7
    lsi f1,a8,0
    lsi f2,a9,0
    mov.s f3,f2
    mov.s f4,f2
    mov.s f5,f2
    mov.s f6,f2
    mov.s f7,f2
    madd.s f4,f1,f10
    madd.s f5,f1,f11
    madd.s f6,f1,f12
    madd.s f7,f1,f13
    mul.s f4,f4,f0
    mul.s f5,f5,f0
    mul.s f6,f6,f0
    mul.s f7,f7,f0
    round.s a8,f4,0
    round.s a9,f5,0
    round.s a10,f6,0
    round.s a11,f7,0
    mov.s f4,f2
    mov.s f5,f2
    madd.s f2,f1,f8
    madd.s f3,f1,f9
    madd.s f4,f1,f14
    madd.s f5,f1,f15
    s16i a8,a1,4
    s16i a9,a1,6
    s16i a10,a1,8
    s16i a11,a1,10
    mul.s f2,f2,f0
    mul.s f3,f3,f0
    mul.s f4,f4,f0
    mul.s f5,f5,f0
    round.s a8,f2,0
    round.s a9,f3,0
    round.s a10,f4,0
    round.s a11,f5,0
    s16i a8,a1,0
    s16i a9,a1,2
    s16i a10,a1,12
    s16i a11,a1,14
    q3sixteen 2,0
    q3sixteen 8,32
    addi a2,a2,14
    addi a3,a3,64
    addi.n a4,a4,-1
    beqz a4,.Lq3Done
    j .Lq3
.Lq3Done:
    retw.n

// Two independent interpolations. Convert |v| to a table index with
// eight fractional bits. Values outside [0, 5) select the ReLU branch.
// a2: input, a3: output (may alias input), a4: pair count,
// a5: aligned value/slope table, a6: initial positive peak bits.
    .align 4
    .global chibi_gelu_pairs
    .type chibi_gelu_pairs,@function
chibi_gelu_pairs:
    entry a1,16
    movi a7,1280
    float.s f14,a7,8
    const.s f15,0
    loopnez a4,.LgEnd
        ee.ldf.64.ip f1,f0,a2,8
        abs.s f2,f0
        abs.s f3,f1
        trunc.s a8,f2,8
        trunc.s a9,f3,8
        olt.s b0,f0,f15
        olt.s b1,f1,f15
        minu a8,a8,a7
        minu a9,a9,a7
        addx8 a10,a8,a5
        addx8 a11,a9,a5
        float.s f4,a8,8
        float.s f5,a9,8
        ee.ldf.64.ip f7,f6,a10,0
        ee.ldf.64.ip f9,f8,a11,0
        sub.s f4,f2,f4
        sub.s f5,f3,f5
        olt.s b2,f2,f14
        olt.s b3,f3,f14
        madd.s f6,f4,f7
        madd.s f8,f5,f9
        movf.s f0,f15,b0
        movf.s f1,f15,b1
        movf.s f6,f2,b2
        movf.s f8,f3,b3
        add.s f0,f6,f0
        add.s f1,f8,f1
        abs.s f2,f0
        abs.s f3,f1
        ee.stf.64.ip f1,f0,a3,8
        rfr a8,f2
        rfr a9,f3
        maxu a6,a6,a8
        maxu a6,a6,a9
.LgEnd:
    mov.n a2,a6
    retw.n

// Four consecutive dots. a2 input, a3 scales, a4 bias, a5 input
// factor, a6 groups, a7 output (can alias input for GDMA staging).
    .macro store4 name,residual
    .align 4
    .global \name
    .type \name,@function
\name:
    entry a1,16
    lsi f12,a5,0
    loopnez a6,.LscEnd\@
        l32i.n a8,a2,0
        l32i.n a9,a2,4
        l32i.n a10,a2,8
        l32i.n a11,a2,12
        ee.ldf.128.ip f7,f6,f5,f4,a3,16
        float.s f0,a8,0
        float.s f1,a9,0
        float.s f2,a10,0
        float.s f3,a11,0
        ee.ldf.128.ip f11,f10,f9,f8,a4,16
        mul.s f0,f0,f4
        mul.s f1,f1,f5
        mul.s f2,f2,f6
        mul.s f3,f3,f7
        madd.s f8,f0,f12
        madd.s f9,f1,f12
        madd.s f10,f2,f12
        madd.s f11,f3,f12
        addi.n a2,a2,16
        .if \residual
        ee.ldf.128.ip f3,f2,f1,f0,a7,0
        add.s f8,f0,f8
        add.s f9,f1,f9
        add.s f10,f2,f10
        add.s f11,f3,f11
        .endif
        ee.stf.128.ip f11,f10,f9,f8,a7,16
.LscEnd\@:
    retw.n
    .endm
    store4 chibi_store4,0
    store4 chibi_accumulate4,1

// Convert four aligned activations while keeping the FP32 factor in f4.
// The quantizer bounds the magnitude before the signed stores.
    .macro pack_acts bits, shift
    .align 4
    .global chibi_pack\bits
    .type chibi_pack\bits,@function
chibi_pack\bits:
    entry a1,16
    lsi f4,a5,0
    loopnez a4,.LpackEnd\@
        ee.ldf.128.ip f3,f2,f1,f0,a2,16
        mul.s f0,f0,f4
        mul.s f1,f1,f4
        mul.s f2,f2,f4
        mul.s f3,f3,f4
        round.s a8,f0,0
        round.s a9,f1,0
        round.s a10,f2,0
        round.s a11,f3,0
        s\bits\()i a8,a3,0
        s\bits\()i a9,a3,1<<\shift
        s\bits\()i a10,a3,2<<\shift
        s\bits\()i a11,a3,3<<\shift
        addi.n a3,a3,4<<\shift
.LpackEnd\@:
    retw.n
    .endm
    pack_acts 8,0
    pack_acts 16,1

// Radix-2 FFT of 256/512 complex samples in bit-reversed order.
// a2 = aligned complex data, a3 = count, a4 = bit-reversed twiddles.
// Retain the ESP-DSP AES3 order (two products rounded before the
// cross terms). Two neighbouring butterflies use one twiddle.
    .align 4
    .global chibi_fft
    .type chibi_fft,@function
chibi_fft:
    entry a1,16
    movi.n a5,1
    srli a6,a3,2
.Lstage:
    mov.n a7,a5
    mov.n a8,a2
    mov.n a9,a4
.Lgroup:
    ee.ldf.64.ip f1,f0,a9,8
    slli a10,a6,4
    add.n a10,a10,a8
    mov.n a11,a8
    mov.n a12,a10
    loopnez a6,.LbutterEnd
        ee.ldf.128.ip f5,f4,f3,f2,a10,16
        ee.ldf.128.ip f9,f8,f7,f6,a8,16
        mul.s f10,f0,f2
        mul.s f11,f0,f3
        mul.s f12,f0,f4
        mul.s f13,f0,f5
        madd.s f10,f1,f3
        msub.s f11,f1,f2
        madd.s f12,f1,f5
        msub.s f13,f1,f4
        sub.s f2,f6,f10
        sub.s f3,f7,f11
        sub.s f4,f8,f12
        sub.s f5,f9,f13
        add.s f6,f6,f10
        add.s f7,f7,f11
        add.s f8,f8,f12
        add.s f9,f9,f13
        ee.stf.128.ip f5,f4,f3,f2,a12,16
        ee.stf.128.ip f9,f8,f7,f6,a11,16
.LbutterEnd:
    mov.n a8,a10
    addi.n a7,a7,-1
    bnez a7,.Lgroup
    slli a5,a5,1
    srli a6,a6,1
    bnez a6,.Lstage
    // The final stage pairs adjacent samples, one twiddle per pair.
    mov.n a7,a2
    loopnez a5,.LfftEnd
        ee.ldf.128.ip f5,f4,f3,f2,a2,16
        ee.ldf.64.ip f1,f0,a4,8
        mul.s f6,f0,f4
        mul.s f7,f0,f5
        madd.s f6,f1,f5
        msub.s f7,f1,f4
        sub.s f8,f2,f6
        sub.s f9,f3,f7
        add.s f10,f2,f6
        add.s f11,f3,f7
        ee.stf.128.ip f9,f8,f11,f10,a7,16
.LfftEnd:
    retw.n

// Round the 16 levels once per block, then look up both nibbles of each byte.
// Expand finite binary16 using the same bit construction as half().
// For a zero exponent, interpret the fraction as units of 2^-24.
    .macro q4_half dst, off
        l16ui a8,a2,\off
        extui a9,a8,10,5
        extui a10,a8,0,15
        beqz a9,.Lsub\@
        slli a10,a10,13
        add.n a10,a10,a12
        srli a8,a8,15
        slli a8,a8,31
        or a10,a10,a8
        wfr \dst,a10
        j .Lnormal\@
.Lsub\@:
        float.s \dst,a10,12
        mul.s \dst,\dst,f14
        bbci a8,15,.Lnormal\@
        neg.s \dst,\dst
.Lnormal\@:
    .endm

    .macro q4_four off
        ee.ldf.128.ip f7,f6,f5,f4,a7,16
        mov.s f8,f2
        mov.s f9,f2
        mov.s f10,f2
        mov.s f11,f2
        madd.s f8,f1,f4
        madd.s f9,f1,f5
        madd.s f10,f1,f6
        madd.s f11,f1,f7
        mul.s f8,f8,f0
        mul.s f9,f9,f0
        mul.s f10,f10,f0
        mul.s f11,f11,f0
        round.s a8,f8,0
        round.s a9,f9,0
        round.s a10,f10,0
        round.s a11,f11,0
        s16i a8,a1,\off
        s16i a9,a1,\off+2
        s16i a10,a1,\off+4
        s16i a11,a1,\off+6
    .endm
    .macro q4_data bits, step, off
        l16ui a7,a2,\off+4
        extui a8,a7,0,4
        extui a9,a7,4,4
        extui a10,a7,8,4
        extui a11,a7,12,4
        addx2 a8,a8,a1
        addx2 a9,a9,a1
        addx2 a10,a10,a1
        addx2 a11,a11,a1
        l16ui a8,a8,0
        l16ui a9,a9,0
        l16ui a10,a10,0
        l16ui a11,a11,0
        s\bits\()i a8,a3,\off*\step
        s\bits\()i a9,a3,(\off+16)*\step
        s\bits\()i a10,a3,(\off+1)*\step
        s\bits\()i a11,a3,(\off+17)*\step
    .endm
    .macro q4_gen bits, step
    .align 4
    .global chibi_unpack4_i\bits
    .type chibi_unpack4_i\bits,@function
chibi_unpack4_i\bits:
    entry a1,48
    lsi f0,a5,0
    movi a12,112
    slli a12,a12,23
    movi a8,1
    float.s f14,a8,12
.Lblock\@:
    q4_half f1,0
    q4_half f2,2
    mov.n a7,a6
    q4_four 0
    q4_four 8
    q4_four 16
    q4_four 24
    .irp off,0,2,4,6,8,10,12,14
        q4_data \bits,\step,\off
    .endr
    addi a2,a2,20
    addi a3,a3,32*\step
    addi.n a4,a4,-1
    bnez a4,.Lblock\@
    retw.n
    .endm
    q4_gen 8,1
    q4_gen 16,2

// Four channels in registers for the entire seven-tap convolution.
// a2 destination, a3 bias, a4 taps[7][192], a5 ordered ring pointers.
    .align 4
    .global chibi_taps7
    .type chibi_taps7,@function
chibi_taps7:
    entry a1,16
    l32i.n a6,a5,0
    l32i.n a7,a5,4
    l32i.n a8,a5,8
    l32i.n a9,a5,12
    l32i.n a10,a5,16
    l32i.n a11,a5,20
    l32i.n a12,a5,24
    movi a13,768
    // Advance one vector after backing up six rows (16 - 6 * 768).
    movi a14,-4592
    movi.n a15,48
    loopnez a15,.Ltap7End
        ee.ldf.128.ip f11,f10,f9,f8,a3,16
        .irp row,a6,a7,a8,a9,a10,a11,a12
        ee.ldf.128.ip f3,f2,f1,f0,\row,16
        .ifc \row,a12
        ee.ldf.128.xp f7,f6,f5,f4,a4,a14
        .else
        ee.ldf.128.xp f7,f6,f5,f4,a4,a13
        .endif
        madd.s f8,f0,f4
        madd.s f9,f1,f5
        madd.s f10,f2,f6
        madd.s f11,f3,f7
        .endr
        ee.stf.128.ip f11,f10,f9,f8,a2,16
.Ltap7End:
    retw.n

// Three FP32 inputs to 192 outputs. Keep bias, then the three
// multiply-adds in input order for each of the four channels.
    .align 4
    .global chibi_project3
    .type chibi_project3,@function
chibi_project3:
    entry a1,16
    lsi f12,a3,0
    lsi f13,a3,4
    lsi f14,a3,8
    movi.n a5,48
    loopnez a5,.Lproj3End
        ee.ldf.128.ip f3,f2,f1,f0,a4,16
        .irp input,f12,f13,f14
        ee.ldf.128.ip f7,f6,f5,f4,a4,16
        madd.s f0,f4,\input
        madd.s f1,f5,\input
        madd.s f2,f6,\input
        madd.s f3,f7,\input
        .endr
        ee.stf.128.ip f3,f2,f1,f0,a2,16
.Lproj3End:
    retw.n
