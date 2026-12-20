// Xtensa S3, one activation vector times a tile of aligned weight rows.
// Calling convention: activation, row data, width, row count, output.
// Each dot product fits ACCX since 1024 * 16000^2 < 2^39.
    .section .iram1,"ax"
// For wide projections, the first four 128-bit vectors stay
// in registers across output rows. Stream the remaining pairs, with the
// final two MACs deliberately issuing no load past the end of the row.
// For 192 inputs unroll all middle pairs and loop over output rows.
// With repeats=0, a4 counts middle pairs for the hardware loop instead.
    .macro dotWide kind, repeats, last
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a2,16
    ee.vld.128.ip q2,a2,16
    ee.vld.128.ip q3,a2,16
    .if \repeats
    loopnez a5,\last
    .else
\last:
    .endif
        mov.n a8,a2
        ee.zero.accx
        ee.vld.128.ip q4,a3,16
        ee.vld.128.ip q5,a3,16
        ee.vmulas.\kind\().accx.ld.ip q4,a3,16,q0,q4
        ee.vmulas.\kind\().accx.ld.ip q5,a3,16,q1,q5
        ee.vmulas.\kind\().accx.ld.ip q4,a3,16,q2,q4
        ee.vld.128.ip q6,a8,16
        ee.vmulas.\kind\().accx.ld.ip q5,a3,16,q3,q5
        ee.vld.128.ip q7,a8,16
        .if \repeats
        .set .Lpairs\@, \repeats
        .else
        .set .Lpairs\@, 1
        loopnez a4,.Ltail\@
        .endif
        .rept .Lpairs\@
        ee.vmulas.\kind\().accx.ld.ip q4,a3,16,q6,q4
        ee.vld.128.ip q6,a8,16
        ee.vmulas.\kind\().accx.ld.ip q5,a3,16,q7,q5
        ee.vld.128.ip q7,a8,16
        .endr
.Ltail\@:
        ee.vmulas.\kind\().accx q6,q4
        ee.vmulas.\kind\().accx q7,q5
    .endm

    .align 4
    .global chibi_dot16_tile
    .type chibi_dot16_tile,@function
chibi_dot16_tile:
    entry a1,16
    ssai 7
    movi a8,192
    bne a4,a8,.L16generic
    dotWide s16, 9, .L16end
        rur.accx_0 a9
        rur.accx_1 a10
        src a9,a10,a9
        s32i.n a9,a6,0
        addi.n a6,a6,4
.L16end:
    retw.n
.L16generic:
    // The 256- and 640-channel rows are too large to fully unroll.
    // Consume four vectors up front and leave two for the final MACs.
    blti a4,64,.L16small
    srli a4,a4,4
    addi.n a4,a4,-3
    dotWide s16, 0, .L16wide
        rur.accx_0 a9
        rur.accx_1 a10
        src a9,a10,a9
        s32i.n a9,a6,0
        addi.n a6,a6,4
        addi.n a5,a5,-1
        bnez a5,.L16wide
    retw.n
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

// Softmax numerator and sum. a2: padded scores, a3: number of pairs,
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
        lsi f0,a2,0
        lsi f1,a2,4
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
        ssi f10,a2,0
        ssi f11,a2,4
        add.s f3,f3,f11
        addi.n a2,a2,8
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
    movi.n a7,0
    movi a8,192
    bne a4,a8,.L8generic
    dotWide s8, 3, .L8end
        ee.srs.accx a9,a7,0
        s32i.n a9,a6,0
        addi.n a6,a6,4
.L8end:
    retw.n
.L8generic:
    blti a4,128,.L8small
    srli a4,a4,5
    addi.n a4,a4,-3
    dotWide s8, 0, .L8wide
        ee.srs.accx a9,a7,0
        s32i.n a9,a6,0
        addi.n a6,a6,4
        addi.n a5,a5,-1
        bnez a5,.L8wide
    retw.n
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
        ee.vmulas.s8.accx.ld.ip q1,a3,16,q0,q1
        ee.vld.128.ip q0,a8,16
        ee.vmulas.s8.accx.ld.ip q3,a3,16,q2,q3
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
.Lquad:
    mov.n a8,a2
    mov.n a11,a1
    outer2 mul.s
    loopnez a4,.LfirstHalf
        outer2 madd.s
.LfirstHalf:
    add.s f0,f0,f1
    add.s f2,f2,f3
    add.s f4,f4,f5
    add.s f6,f6,f7
    ee.stf.128.ip f6,f4,f2,f0,a11,0
    outer2 mul.s
    loopnez a4,.LsecondHalf
        outer2 madd.s
.LsecondHalf:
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
    ssi f8,a9,0
    ssi f9,a9,4
    ssi f10,a10,0
    ssi f11,a10,4
    addi.n a9,a9,8
    addi.n a10,a10,8
    bnez a5,.Lquad
    retw.n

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
    .global chibi_sum192
    .type chibi_sum192,@function
chibi_sum192:
    entry a1,16
    movi.n a4,48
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
    .global chibi_center192
    .type chibi_center192,@function
chibi_center192:
    entry a1,16
    movi.n a4,48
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
    .global chibi_affine192
    .type chibi_affine192,@function
chibi_affine192:
    entry a1,16
    movi.n a6,48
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
