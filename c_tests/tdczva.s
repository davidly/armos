// DCZID_EL0 advertises 64-byte blocks. DC ZVA must zero exactly the
// naturally aligned block containing its operand, leaving guards intact.
.global _start
.text
_start:
    mov x16, #1
    hint #40 // CHKFEAT must preserve x16 when GCS is absent
    cmp x16, #1
    b.ne fail
    mrs x0, dczid_el0
    cmp x0, #4
    b.ne fail
    adr x1, buffer
    mov x2, #192
    mov w3, #0x5a
fill:
    strb w3, [x1], #1
    subs x2, x2, #1
    b.ne fill
    adr x1, buffer
    add x0, x1, #81 // an unaligned address in the middle 64-byte block
    dc zva, x0
    mov x2, #0
check:
    ldrb w3, [x1, x2]
    mov w4, #0x5a
    cmp x2, #64
    b.lo compare
    cmp x2, #128
    b.hs compare
    mov w4, #0
compare:
    cmp w3, w4
    b.ne fail
    add x2, x2, #1
    cmp x2, #192
    b.ne check
    mov x0, #0
    b exit
fail:
    mov x0, #1
exit:
    mov x8, #93
    svc #0
.bss
.balign 64
buffer: .skip 192
