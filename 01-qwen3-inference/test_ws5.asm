
; test_ws5.asm — WS5 tok_build_chat_prompt unit harness (synthetic vocab).
; Builds a fake tokenizer blob + merge HT in BSS mirroring SmolLM2/Qwen pieces:
;   byte_to_tok: identity-ish map for needed bytes -> base ids (see python)
;   HT: merges for "user"->[4093], "assistant" BPE pieces, "\n"->198, "\n\n"->1116
; Protocol: argv-less; sets g_ctx specials per scenario from stdin header bytes?
; Simpler: two scenarios compiled-in via env byte read from stdin first line:
;   stdin: [u32 im_start][u32 im_end][u32 think_s][u32 think_e][u32 nl][u32 nl2][u8 think_mode][prompt..]
;   stdout: u32 count + count*u32 ids (matches tok_build_chat_prompt return)
bits 64
default rel
%include "constants.inc"
extern tok_build_chat_prompt
extern g_ctx
extern sys_write_all
extern sys_exit_group
section .text
global _start
_start:
    and rsp, -16
    ; read all stdin into inbuf (up to 16KB)
    xor rbx, rbx
.read_lp:
    cmp rbx, 16384
    jae .read_done
    xor edi, edi
    lea rsi, [rel inbuf]
    add rsi, rbx
    mov rdx, 16384
    sub rdx, rbx
    xor eax, eax
    syscall
    test rax, rax
    jle .read_done
    add rbx, rax
    jmp .read_lp
.read_done:
    mov [rel in_len], rbx
    ; scenario fields from first 25 bytes
    lea rax, [rel g_ctx]
    mov ecx, [rel inbuf + 0]
    mov [rax + CTX_IM_START], ecx
    mov ecx, [rel inbuf + 4]
    mov [rax + CTX_IM_END], ecx
    mov ecx, [rel inbuf + 8]
    mov [rax + CTX_THINK_START], ecx
    mov ecx, [rel inbuf + 12]
    mov [rax + CTX_THINK_END], ecx
    mov ecx, [rel inbuf + 16]
    mov [rax + CTX_NL], ecx
    mov ecx, [rel inbuf + 20]
    mov [rax + CTX_NL2], ecx
    movzx ecx, byte [rel inbuf + 24]
    mov [rel think_mode], ecx
    ; fill HT with EMPTY rank 0xFFFFFFFF (BSS is zero; encoder needs rank!=0 empty)
    lea rax, [rel ht]
    mov ecx, 524288*4
    mov edx, 0xFFFFFFFF
.fill_lp:
    test rcx, rcx
    jz .fill_done
    mov [rax], edx
    add rax, 4
    sub rcx, 4
    jmp .fill_lp
.fill_done:
    ; wire tokenizer pointers
    lea rax, [rel g_ctx]
    lea rcx, [rel b2t]
    mov [rax + CTX_B2T_PTR], rcx
    lea rcx, [rel ht]
    mov [rax + CTX_HT_PTR], rcx
    mov qword [rax + CTX_HT_MASK], 524287
    mov qword [rax + CTX_VOCAB_SIZE], 49152
    ; init b2t + ht (generated)
    mov dword [rel b2t + 468], 1117
    mov dword [rel b2t + 460], 1115
    mov dword [rel b2t + 404], 1101
    mov dword [rel b2t + 456], 1114
    mov dword [rel b2t + 388], 1097
    mov dword [rel b2t + 420], 1105
    mov dword [rel b2t + 464], 1116
    mov dword [rel b2t + 440], 1110
    mov dword [rel b2t + 40], 1010
    mov dword [rel b2t + 288], 1072
    mov dword [rel b2t + 420], 1105
    mov dword [rel b2t + 128], 1032
    mov rax, 12889196856411
    mov [rel ht + 2483152], rax
    mov dword [rel ht + 2483160], 5001
    mov dword [rel ht + 2483164], 4
    mov rax, 12893491823708
    mov [rel ht + 3450064], rax
    mov dword [rel ht + 3450072], 5002
    mov dword [rel ht + 3450076], 6
    mov rax, 8594229560397
    mov [rel ht + 3466544], rax
    mov dword [rel ht + 3466552], 2002
    mov dword [rel ht + 3466556], 1
    mov rax, 4337916969970
    mov [rel ht + 3497440], rax
    mov dword [rel ht + 3497448], 6100
    mov dword [rel ht + 3497452], 9
    mov rax, 4711579124822
    mov [rel ht + 4021184], rax
    mov dword [rel ht + 4021192], 3003
    mov dword [rel ht + 4021196], 7
    mov rax, 4797478470747
    mov [rel ht + 4312896], rax
    mov dword [rel ht + 4312904], 2001
    mov dword [rel ht + 4312908], 0
    mov rax, 4745938863195
    mov [rel ht + 4591712], rax
    mov dword [rel ht + 4591720], 3002
    mov dword [rel ht + 4591724], 5
    mov rax, 4711579124827
    mov [rel ht + 4777584], rax
    mov dword [rel ht + 4777592], 3001
    mov dword [rel ht + 4777596], 3
    mov rax, 12897786791004
    mov [rel ht + 7621136], rax
    mov dword [rel ht + 7621144], 5003
    mov dword [rel ht + 7621148], 8
    mov rax, 8598524527706
    mov [rel ht + 7926528], rax
    mov dword [rel ht + 7926536], 4093
    mov dword [rel ht + 7926540], 2
    ; prompt = inbuf+25, NUL-terminate at in_len
    lea rax, [rel inbuf]
    mov rcx, [rel in_len]
    mov byte [rax + rcx], 0
    lea rdi, [rel inbuf + 25]
    lea rsi, [rel outbuf + 4]
    mov edx, 4096
    xor ecx, ecx
    mov r8d, [rel think_mode]
    call tok_build_chat_prompt
    mov [rel outbuf], eax
    lea rsi, [rel outbuf]
    lea rdx, [rax*4 + 4]
    mov edi, 1
    call sys_write_all
    xor edi, edi
    call sys_exit_group
section .bss
inbuf: resb 16400
outbuf: resb 16400
in_len: resq 1
think_mode: resd 1
b2t: resd 256
ht: resb 524288*16
