// Xtensa S3, one activation vector times a tile of aligned weight rows.
// Calling convention: activation, row data, width, row count, output.
// Each dot product fits ACCX since 1024 * 16000^2 < 2^39.
    .section .iram1,"ax"
    .align 4
    .global chibi_dot16_tile
    .type chibi_dot16_tile,@function
chibi_dot16_tile:
    entry a1,16
    movi.n a7,0
    srli a4,a4,4
    addi a4,a4,-1
.Lrow:
    mov.n a8,a2
    wur.accx_0 a7
    wur.accx_1 a7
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
    srli a9,a9,7
    slli a10,a10,25
    or a9,a9,a10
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
    movi.n a9,0
    lsi f15,a7,0
    srli a4,a4,2
    addi a4,a4,-1
.Latt:
    mov.n a8,a2
    ee.ldf.128.ip f11,f10,f9,f8,a8,16
    ee.ldf.128.ip f7,f6,f5,f4,a3,16
    wfr f0,a9
    wfr f1,a9
    wfr f2,a9
    wfr f3,a9
    loopnez a4,.Lsum
        madd.s f0,f4,f8
        madd.s f1,f5,f9
        madd.s f2,f6,f10
        madd.s f3,f7,f11
        ee.ldf.128.ip f11,f10,f9,f8,a8,16
        ee.ldf.128.ip f7,f6,f5,f4,a3,16
.Lsum:
    madd.s f0,f4,f8
    madd.s f1,f5,f9
    madd.s f2,f6,f10
    madd.s f3,f7,f11
    add.s f0,f0,f1
    addi.n a5,a5,-1
    add.s f0,f0,f2
    add.s f0,f0,f3
    mul.s f0,f0,f15
    ssi f0,a6,0
    addi.n a6,a6,4
    bnez a5,.Latt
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
