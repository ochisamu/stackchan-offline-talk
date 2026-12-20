// Xtensa S3, one activation vector times a tile of aligned weight rows.
// Calling convention: activation, row data, width, row count, output.
// Each dot product fits ACCX since 1024 * 16000^2 < 2^39.
    .section .iram1,"ax"
// For 192-wide speech projections, the first four 128-bit vectors stay
// in registers across output rows. Stream the remaining pairs, with the
// final two MACs deliberately issuing no load past the end of the row.
    .macro dot192 kind, repeats, last
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a2,16
    ee.vld.128.ip q2,a2,16
    ee.vld.128.ip q3,a2,16
    loopnez a5,\last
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
        .rept \repeats
        ee.vmulas.\kind\().accx.ld.ip q4,a3,16,q6,q4
        ee.vld.128.ip q6,a8,16
        ee.vmulas.\kind\().accx.ld.ip q5,a3,16,q7,q5
        ee.vld.128.ip q7,a8,16
        .endr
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
    dot192 s16, 9, .L16end
        rur.accx_0 a9
        rur.accx_1 a10
        src a9,a10,a9
        s32i.n a9,a6,0
        addi.n a6,a6,4
.L16end:
    retw.n
.L16generic:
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

// Softmax numerator and its sum. a2: scores, a3: count, a4: peak
// (overwritten with sum), a5: constants. Compute 2^(-k) times the
// seventh-degree Taylor polynomial on [-ln(2), 0], in Horner order.
// For the final t / 7!, 5040 = 315 * 16. Multiply the normalized
// significand by round(2^40 / 315), then round the 64-bit product.
// The error is below 0.00025 ulp, less than the smallest possible
// distance to a halfway point (1/630). See tests/chibi_softmax_test.cpp.
    .align 4
    .global chibi_softmax
    .type chibi_softmax,@function
chibi_softmax:
    entry a1,16
    lsi f1,a4,0
    movi.n a6,0
    wfr f2,a6
    lsi f3,a5,0
    lsi f4,a5,4
    lsi f5,a5,8
    lsi f6,a5,12
    lsi f7,a5,16
    lsi f8,a5,20
    lsi f9,a5,24
    lsi f10,a5,28
    lsi f11,a5,32
    movi a5,1
    slli a5,a5,23
    movi a7,315
    slli a7,a7,15
    movi a8,0xd00d00d0
    movi a9,127
    loopnez a3,.Lsoftend
        lsi f0,a2,0
        wfr f15,a6
        sub.s f0,f0,f1
        olt.s b0,f0,f3
        bf b0,.Lsoftnormal
        j .Lsoftstore
.Lsoftnormal:
        mul.s f12,f0,f4
        trunc.s a10,f12,0
        float.s f12,a10,0
        sub a10,a9,a10
        madd.s f0,f12,f5
        slli a10,a10,23
        mov.s f13,f6
        rfr a11,f0
        wfr f14,a10
        extui a12,a11,23,8
        // Subtracting terms this small cannot change 1/720 in FP32.
        blti a12,16,.Lpoly
        // m is the 24-bit significand. Normalize m/315 to [2^15,2^16).
        slli a12,a11,9
        extui a11,a11,23,9
        srli a12,a12,9
        or a12,a12,a5
        sub a13,a12,a7
        slli a14,a12,1
        movltz a12,a14,a13
        // round(m * 256 / 315), with <0.00025 ulp error before rounding.
        muluh a14,a12,a8
        mull a15,a12,a8
        srli a13,a13,31
        addi a11,a11,-13
        sub a11,a11,a13
        srli a15,a15,31
        slli a11,a11,23
        add a14,a14,a15
        add a11,a11,a14
        wfr f12,a11
        add.s f13,f13,f12
.Lpoly:
        mov.s f12,f7
        mov.s f15,f8
        madd.s f12,f0,f13
        mov.s f13,f9
        madd.s f15,f0,f12
        mov.s f12,f10
        madd.s f13,f0,f15
        mov.s f15,f11
        madd.s f12,f0,f13
        mov.s f13,f11
        madd.s f15,f0,f12
        madd.s f13,f0,f15
        mul.s f15,f13,f14
.Lsoftstore:
        ssi f15,a2,0
        add.s f2,f2,f15
        addi.n a2,a2,4
.Lsoftend:
    ssi f2,a4,0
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
    dot192 s8, 3, .L8end
        ee.srs.accx a9,a7,0
        s32i.n a9,a6,0
        addi.n a6,a6,4
.L8end:
    retw.n
.L8generic:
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
