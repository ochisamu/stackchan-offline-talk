// Xtensa S3. Both inputs 16-byte aligned, length a positive multiple of 8.
// 1024 * 16000^2 fits ACCX. Return the signed product shifted by seven.
    .section .iram1,"ax"
    .align 4
    .global chibi_dot16
    .type chibi_dot16,@function
chibi_dot16:
    entry a1,16
    movi.n a5,0
    wur.accx_0 a5
    wur.accx_1 a5
    srli a4,a4,3
    addi a4,a4,-1
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a3,16
    loopnez a4,.Llast
        ee.vmulas.s16.accx.ld.ip q1,a3,16,q0,q1
        ee.vld.128.ip q0,a2,16
.Llast:
    ee.vmulas.s16.accx q0,q1
    rur.accx_0 a2
    rur.accx_1 a3
    srli a2,a2,7
    slli a3,a3,25
    or a2,a2,a3
    retw.n
