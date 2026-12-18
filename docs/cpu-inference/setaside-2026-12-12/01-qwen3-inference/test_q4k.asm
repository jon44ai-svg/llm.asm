; ============================================================================
; test_q4k.asm — standalone unit binary for the v3 K-quant kernels.
;
; Protocol (stdin -> stdout, all little-endian):
;   stdin : [x       : 1024 f32 (4096B)]
;           [packed4 : 8 rows x 576B Q4_K]
;           [packed6 : 8 rows x 840B Q6_K]
;           [gguf4   : 4 blocks Q4_K from GGUF (576B)]
;   stdout: [deq4    : 1024 f32] [deq6 : 1024 f32] [deqgg : 1024 f32]
;           [mm4 x8 f32] [mm6 x8 f32]
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_write_all
extern sys_exit_group
extern dequant_row_q4k
extern dequant_row_q6k
extern matmul_q4k_range
extern matmul_q6k_range

%define K_TEST 1024
%define IN_BYTES (4096 + 4608 + 6720 + 576)

section .text
global _start

read_all:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .done
    xor     edi, edi
    mov     rsi, rbx
    mov     rdx, r12
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      .lp
    test    rax, rax
    jle     .done
    add     rbx, rax
    sub     r12, rax
    jmp     .lp
.done:
    pop     r12
    pop     rbx
    ret

_start:
    and     rsp, -16
    lea     rdi, [rel in_x]
    mov     rsi, IN_BYTES
    call    read_all
    test    rax, rax
    jz      .fail

    ; dequant_row_q4k(packed4, deq4, 1024)
    lea     rdi, [rel in_p4]
    lea     rsi, [rel out_d4]
    mov     edx, K_TEST
    call    dequant_row_q4k

    ; dequant_row_q6k(packed6, deq6, 1024)
    lea     rdi, [rel in_p6]
    lea     rsi, [rel out_d6]
    mov     edx, K_TEST
    call    dequant_row_q6k

    ; dequant_row_q4k(gguf4, deqgg, 1024)
    lea     rdi, [rel in_pg]
    lea     rsi, [rel out_dg]
    mov     edx, K_TEST
    call    dequant_row_q4k

    ; matmul_q4k_range(packed4, x, mm4out, 1024, 0, 1)
    lea     rdi, [rel in_p4]
    lea     rsi, [rel in_x]
    lea     rdx, [rel out_mm4]
    mov     rcx, K_TEST
    xor     r8d, r8d
    mov     r9, 8
    call    matmul_q4k_range

    ; matmul_q6k_range(packed6, x, mm6out, 1024, 0, 1)
    lea     rdi, [rel in_p6]
    lea     rsi, [rel in_x]
    lea     rdx, [rel out_mm6]
    mov     rcx, K_TEST
    xor     r8d, r8d
    mov     r9, 8
    call    matmul_q6k_range

    mov     edi, 1
    lea     rsi, [rel out_d4]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_d6]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_dg]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_mm4]
    mov     edx, 32
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_mm6]
    mov     edx, 32
    call    sys_write_all

    xor     edi, edi
    call    sys_exit_group

.fail:
    mov     edi, 1
    call    sys_exit_group

section .bss
alignb 64
in_x:   resb 4096
in_p4:  resb 4608
in_p6:  resb 6720
in_pg:  resb 576
alignb 64
out_d4: resb 4096
out_d6: resb 4096
out_dg: resb 4096
out_mm4: resd 8
out_mm6: resd 8
