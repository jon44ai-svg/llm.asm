; ============================================================================
; test_k123.asm — standalone unit binary for the WS2 K-quants (Q5_K/Q2_K/Q3_K).
;
; Protocol (stdin -> stdout, all little-endian):
;   stdin : [x       : 1024 f32 (4096B)]
;           [packed5 : 8 rows x 704B Q5_K (4 blocks/row)]
;           [packed2 : 8 rows x 336B Q2_K]
;           [packed3 : 8 rows x 440B Q3_K]
;           [gguf5   : 4 blocks Q5_K from a real GGUF tensor (704B)]
;   stdout: [deq5 1024 f32][deq2 1024 f32][deq3 1024 f32][deqgg 1024 f32]
;           [mm5 x8 f32][mm2 x8 f32][mm3 x8 f32]
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_write_all
extern sys_exit_group
extern dequant_row_q5k
extern dequant_row_q2k
extern dequant_row_q3k
extern matmul_q5k_range
extern matmul_q2k_range
extern matmul_q3k_range

%define K_TEST 1024
%define IN_BYTES (4096 + 5632 + 2688 + 3520 + 704)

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

    lea     rdi, [rel in_p5]
    lea     rsi, [rel out_d5]
    mov     edx, K_TEST
    call    dequant_row_q5k

    lea     rdi, [rel in_p2]
    lea     rsi, [rel out_d2]
    mov     edx, K_TEST
    call    dequant_row_q2k

    lea     rdi, [rel in_p3]
    lea     rsi, [rel out_d3]
    mov     edx, K_TEST
    call    dequant_row_q3k

    lea     rdi, [rel in_pg]
    lea     rsi, [rel out_dg]
    mov     edx, K_TEST
    call    dequant_row_q5k

    lea     rdi, [rel in_p5]
    lea     rsi, [rel in_x]
    lea     rdx, [rel out_m5]
    mov     rcx, K_TEST
    xor     r8d, r8d
    mov     r9, 8
    call    matmul_q5k_range

    lea     rdi, [rel in_p2]
    lea     rsi, [rel in_x]
    lea     rdx, [rel out_m2]
    mov     rcx, K_TEST
    xor     r8d, r8d
    mov     r9, 8
    call    matmul_q2k_range

    lea     rdi, [rel in_p3]
    lea     rsi, [rel in_x]
    lea     rdx, [rel out_m3]
    mov     rcx, K_TEST
    xor     r8d, r8d
    mov     r9, 8
    call    matmul_q3k_range

    mov     edi, 1
    lea     rsi, [rel out_d5]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_d2]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_d3]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_dg]
    mov     edx, K_TEST * 4
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_m5]
    mov     edx, 32
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_m2]
    mov     edx, 32
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out_m3]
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
in_p5:  resb 5632
in_p2:  resb 2688
in_p3:  resb 3520
in_pg:  resb 704
alignb 64
out_d5: resb 4096
out_d2: resb 4096
out_d3: resb 4096
out_dg: resb 4096
out_m5: resd 8
out_m2: resd 8
out_m3: resd 8
