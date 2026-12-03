// Validates Arm64 floating point NaN propagation with the default FPCR (DN=0, AH=0).
// Arm returns the first signaling NaN operand quieted, else the first quiet NaN operand,
// keeping the payload. Invalid operations return the default NaN 0x7fc00000 / 0x7ff8000000000000.
// Payloads are easy to lose in an emulator: RISC-V hosts return their canonical NaN for every
// host float<->double conversion and arithmetic result, so these checks catch that.
// Expected values were taken from a Raspberry Pi 5 (Cortex-A76).

.equ ONE,     0x3f800000
.equ TWO,     0x40000000
.equ THREE,   0x40400000
.equ FOUR,    0x40800000
.equ FIVE,    0x40a00000
.equ NTHREE,  0xc0400000
.equ ZERO,    0x00000000
.equ INF,     0x7f800000
.equ NEG1,    0xbf800000
.equ ONEHALF, 0x3fc00000
.equ QA,      0x7fc00123        // quiet NaNs with payloads
.equ QB,      0x7fc00456
.equ NQ,      0xffc00789
.equ SA,      0x7f800abc        // signaling NaN
.equ QSA,     0x7fc00abc        // SA quieted
.equ DN,      0x7fc00000        // default NaN

.equ DONE,    0x3ff0000000000000
.equ DTWO,    0x4000000000000000
.equ D1_5,    0x3ff8000000000000
.equ DNEG1,   0xbff0000000000000
.equ DQA,     0x7ff8123400000000
.equ DQB,     0x7ff8000000000456
.equ DSA,     0x7ff0000000000abc
.equ DQSA,    0x7ff8000000000abc
.equ DDN,     0x7ff8000000000000

.macro LDS sreg, bits
    ldr      w9, =\bits
    fmov     \sreg, w9
.endm

.macro LDD dreg, bits
    ldr      x9, =\bits
    fmov     \dreg, x9
.endm

.macro CHKS sreg, bits
    fmov     w10, \sreg
    ldr      w11, =\bits
    bl       check
.endm

.macro CHKD dreg, bits
    fmov     x10, \dreg
    ldr      x11, =\bits
    bl       check
.endm

// load v<n>.4s lanes
.macro LDV4S n, b0, b1, b2, b3
    ldr      w9, =\b0
    str      w9, [x21]
    ldr      w9, =\b1
    str      w9, [x21, #4]
    ldr      w9, =\b2
    str      w9, [x21, #8]
    ldr      w9, =\b3
    str      w9, [x21, #12]
    ldr      q\n, [x21]
.endm

.macro LDV2D n, b0, b1
    ldr      x9, =\b0
    str      x9, [x21]
    ldr      x9, =\b1
    str      x9, [x21, #8]
    ldr      q\n, [x21]
.endm

// check v<n>.4s lanes. the vector is saved since check may call printf
.macro CHKV4S n, b0, b1, b2, b3
    str      q\n, [x21, #16]
    ldr      w10, [x21, #16]
    ldr      w11, =\b0
    bl       check
    ldr      w10, [x21, #20]
    ldr      w11, =\b1
    bl       check
    ldr      w10, [x21, #24]
    ldr      w11, =\b2
    bl       check
    ldr      w10, [x21, #28]
    ldr      w11, =\b3
    bl       check
.endm

.macro CHKV2D n, b0, b1
    str      q\n, [x21, #16]
    ldr      x10, [x21, #16]
    ldr      x11, =\b0
    bl       check
    ldr      x10, [x21, #24]
    ldr      x11, =\b1
    bl       check
.endm

.text
.align 4

// x10 = actual, x11 = expected. x19 counts checks, x20 counts failures
check:
    add      x19, x19, #1
    cmp      x10, x11
    b.ne     1f
    ret
1:  stp      x29, x30, [sp, #-16]!
    mov      x3, x11
    mov      x2, x10
    mov      x1, x19
    adrp     x0, failString
    add      x0, x0, :lo12:failString
    bl       printf
    add      x20, x20, #1
    ldp      x29, x30, [sp], #16
    ret

.global main
.type main, %function
main:
    stp      x29, x30, [sp, #-48]!
    mov      x29, sp
    stp      x19, x20, [sp, #16]
    str      x21, [sp, #32]
    mov      x19, #0
    mov      x20, #0
    adrp     x21, vbuf
    add      x21, x21, :lo12:vbuf

    // scalar single precision: the first signaling NaN wins, else the first quiet NaN
    LDS      s0, QA
    LDS      s1, ONE
    fadd     s2, s0, s1
    CHKS     s2, QA                         // 1
    LDS      s0, QB
    fadd     s2, s1, s0
    CHKS     s2, QB                         // 2
    LDS      s0, QA
    LDS      s1, QB
    fadd     s2, s0, s1
    CHKS     s2, QA                         // 3
    LDS      s1, SA
    fadd     s2, s0, s1
    CHKS     s2, QSA                        // 4
    LDS      s0, SA
    LDS      s1, ONE
    fsub     s2, s0, s1
    CHKS     s2, QSA                        // 5
    LDS      s0, NQ
    LDS      s1, TWO
    fmul     s2, s0, s1
    CHKS     s2, NQ                         // 6
    LDS      s0, ONE
    LDS      s1, QB
    fdiv     s2, s0, s1
    CHKS     s2, QB                         // 7
    LDS      s0, ZERO
    fdiv     s2, s0, s0
    CHKS     s2, DN                         // 8
    LDS      s0, QA
    fsqrt    s2, s0
    CHKS     s2, QA                         // 9
    LDS      s0, NEG1
    fsqrt    s2, s0
    CHKS     s2, DN                         // 10

    // min/max: FMAX/FMIN propagate NaNs. FMAXNM/FMINNM ignore a quiet NaN but not a signaling one
    LDS      s0, QA
    LDS      s1, ONE
    fmax     s2, s0, s1
    CHKS     s2, QA                         // 11
    LDS      s0, QB
    fmin     s2, s1, s0
    CHKS     s2, QB                         // 12
    LDS      s0, QA
    fmaxnm   s2, s0, s1
    CHKS     s2, ONE                        // 13
    LDS      s0, SA
    fminnm   s2, s0, s1
    CHKS     s2, QSA                        // 14
    LDS      s0, QA
    LDS      s1, QB
    fmaxnm   s2, s0, s1
    CHKS     s2, QA                         // 15

    // fused multiply-add: the addend is checked first, and inf * 0 gives the default NaN
    LDS      s0, ONE
    LDS      s1, TWO
    LDS      s2, QA
    fmadd    s3, s0, s1, s2
    CHKS     s3, QA                         // 16
    LDS      s0, QB
    fmadd    s3, s0, s1, s2
    CHKS     s3, QA                         // 17
    LDS      s0, SA
    fmadd    s3, s0, s1, s2
    CHKS     s3, QSA                        // 18
    LDS      s0, INF
    LDS      s1, ZERO
    fmadd    s3, s0, s1, s2
    CHKS     s3, DN                         // 19
    LDS      s0, QB
    LDS      s1, TWO
    LDS      s2, ONE
    fmsub    s3, s0, s1, s2
    CHKS     s3, 0xffc00456                 // 20  fmsub negates the first multiplicand, NaN or not

    LDS      s0, NQ
    LDS      s1, ONE
    fabd     s2, s0, s1
    CHKS     s2, 0x7fc00789                 // 21

    LDS      s0, QA
    frintn   s2, s0
    CHKS     s2, QA                         // 22
    LDS      s0, SA
    frintz   s2, s0
    CHKS     s2, QSA                        // 23

    // precision conversions keep the payload
    LDS      s0, QA
    fcvt     d2, s0
    CHKD     d2, 0x7ff8002460000000         // 24
    LDS      s0, SA
    fcvt     d2, s0
    CHKD     d2, 0x7ff8015780000000         // 25
    LDD      d0, DQA
    fcvt     s2, d0
    CHKS     s2, 0x7fc091a0                 // 26
    LDD      d0, DSA
    fcvt     s2, d0
    CHKS     s2, DN                         // 27

    // scalar double precision
    LDD      d0, DQA
    LDD      d1, DONE
    fadd     d2, d0, d1
    CHKD     d2, DQA                        // 28
    LDD      d1, DSA
    fadd     d2, d0, d1
    CHKD     d2, DQSA                       // 29
    LDD      d0, DQB
    fsqrt    d2, d0
    CHKD     d2, DQB                        // 30
    LDD      d1, DONE
    fmax     d2, d1, d0
    CHKD     d2, DQB                        // 31
    LDD      d0, DSA
    fmul     d2, d0, d1
    CHKD     d2, DQSA                       // 32
    LDD      d0, DONE
    LDD      d2, DQA
    fmadd    d3, d0, d0, d2
    CHKD     d3, DQA                        // 33

    // vector single precision
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fadd     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QA, QB, QSA, FOUR           // 34-37
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fmul     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QA, QB, QSA, FOUR           // 38-41
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fsub     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QA, QB, QSA, ZERO           // 42-45
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fdiv     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QA, QB, QSA, ONE            // 46-49
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fmax     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QA, QB, QSA, TWO            // 50-53
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fminnm   v0.4s, v1.4s, v2.4s
    CHKV4S   0, ONE, ONE, QSA, TWO          // 54-57
    LDV4S    0, QB, ONE, ONE, ONE
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fmla     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QB, QB, QSA, FIVE           // 58-61
    LDV4S    0, QB, ONE, ONE, ONE
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fmls     v0.4s, v1.4s, v2.4s
    CHKV4S   0, QB, QB, 0xffc00abc, NTHREE  // 62-65  fmls negates the first multiplicand
    LDV4S    1, QA, FOUR, SA, NEG1
    fsqrt    v0.4s, v1.4s
    CHKV4S   0, QA, TWO, QSA, DN            // 66-69
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    faddp    v0.4s, v1.4s, v2.4s
    CHKV4S   0, QA, QSA, QB, THREE          // 70-73
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fmul     v0.4s, v1.4s, v2.s[0]
    CHKV4S   0, QA, ONE, QSA, TWO           // 74-77
    LDV4S    0, ONE, ONE, ONE, ONE
    LDV4S    1, QA, ONE, SA, TWO
    LDV4S    2, ONE, QB, ONE, TWO
    fmla     v0.4s, v1.4s, v2.s[1]
    CHKV4S   0, QA, QB, QSA, QB             // 78-81
    LDV4S    1, QA, ONE, SA, TWO
    fmaxv    s0, v1.4s
    CHKS     s0, QA                         // 82
    LDV4S    1, QA, ONE, SA, TWO
    fmaxp    s0, v1.2s
    CHKS     s0, QA                         // 83
    LDV4S    1, ONE, QB, SA, TWO
    faddp    s0, v1.2s
    CHKS     s0, QB                         // 84

    // vector precision conversions
    LDV4S    1, QA, ONEHALF, SA, NEG1
    fcvtl    v0.2d, v1.2s
    CHKV2D   0, 0x7ff8002460000000, D1_5    // 85-86
    LDV4S    1, QA, ONEHALF, SA, NEG1
    fcvtl2   v0.2d, v1.4s
    CHKV2D   0, 0x7ff8015780000000, DNEG1   // 87-88
    LDV2D    1, DQA, D1_5
    fcvtn    v0.2s, v1.2d
    fmov     w10, s0
    ldr      w11, =0x7fc091a0
    bl       check                          // 89
    mov      w10, v0.s[1]
    ldr      w11, =ONEHALF
    bl       check                          // 90
    LDV4S    1, QA, ONEHALF, SA, NEG1
    frintn   v0.4s, v1.4s
    CHKV4S   0, QA, TWO, QSA, NEG1          // 91-94

    // the other vector rounding modes on 1.5, -1.5, 2.5, and a quiet NaN
    LDV4S    1, ONEHALF, 0xbfc00000, 0x40200000, QA
    frintm   v0.4s, v1.4s
    CHKV4S   0, ONE, 0xc0000000, TWO, QA    // 95-98
    frintp   v0.4s, v1.4s
    CHKV4S   0, TWO, NEG1, THREE, QA        // 99-102
    frintz   v0.4s, v1.4s
    CHKV4S   0, ONE, NEG1, TWO, QA          // 103-106
    frinta   v0.4s, v1.4s
    CHKV4S   0, TWO, 0xc0000000, THREE, QA  // 107-110
    frinti   v0.4s, v1.4s
    CHKV4S   0, TWO, 0xc0000000, TWO, QA    // 111-114
    frintx   v0.4s, v1.4s
    CHKV4S   0, TWO, 0xc0000000, TWO, QA    // 115-118
    LDV2D    1, 0x4004000000000000, DSA
    frintn   v0.2d, v1.2d
    CHKV2D   0, DTWO, DQSA                  // 119-120

    // vector double precision
    LDV2D    1, DQA, DONE
    LDV2D    2, DONE, DSA
    fadd     v0.2d, v1.2d, v2.2d
    CHKV2D   0, DQA, DQSA                   // 121-122

    cbnz     x20, main_failed
    adrp     x0, passString
    add      x0, x0, :lo12:passString
    mov      x1, x19
    bl       printf
    mov      w0, #0
    b        main_exit

  main_failed:
    adrp     x0, summaryString
    add      x0, x0, :lo12:summaryString
    mov      x1, x20
    mov      x2, x19
    bl       printf
    mov      w0, #1

  main_exit:
    ldp      x19, x20, [sp, #16]
    ldr      x21, [sp, #32]
    ldp      x29, x30, [sp], #48
    ret
    .ltorg

.section .rodata
  passString:
    .string "fp nan propagation: %ld checks passed\n"
  failString:
    .string "fp nan check %ld failed: got %#lx expected %#lx\n"
  summaryString:
    .string "fp nan propagation: %ld of %ld checks failed\n"

.bss
.align 4
  vbuf:
    .zero 32
