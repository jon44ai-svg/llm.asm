; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
; ============================================================================

bits 64
default rel

%include "constants.inc"
%define USER_SCRATCH_TOKENS 8192

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_build_chat_prompt
global tok_write_stdout

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; ----------------------------------------------------------------------------
tok_encode_bpe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cmp     rsi, rcx
    jbe     .len_ok
    mov     rsi, rcx
.len_ok:
    test    rsi, rsi
    jz      .ret_zero

    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     r15, rdx                    ; out_toks
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = (key * FIB_MULT_64) >> 45
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT
    lea     r12, [r14 + 1]              ; at most mask+1 probes (stops a full table)

.probe_lp:
    test    r12, r12
    jz      .scan_next
    dec     r12
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    mov     rax, rbx
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     rbx, r8                     ; think_mode

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
    ; WS5: chat specials come from g_ctx (header-carried, or the loader's
    ; Qwen3 TOK_* fallback for legacy files) -- never immediates. Role words
    ; are BPE-derived so multi-token models (no single "assistant" piece,
    ; e.g. SmolLM2) work; on Qwen they yield [872]/[77091] exactly.
    ; Reserve: 3 prefix + user + 2 suffix + assistant(<=8) + 1 + think(4).
    cmp     r14, 24
    jb      .ret_zero_chat
    lea     rax, [rel g_ctx]
    mov     [rel ctx_save], rax         ; tok_encode_bpe clobbers ctx regs

    ; BPE("user") -> scratch (max 8 toks; "user" is <=8 bytes in any vocab)
    lea     rdi, [rel str_user]
    mov     esi, 4
    lea     rdx, [rel role_scratch]
    mov     ecx, 4                      ; max_toks>=len: BPE clamps len to max
    call    tok_encode_bpe
    mov     [rel role_user_n], rax
    ; BPE("assistant") -> scratch+32 (9 bytes -> <=8 toks kept; see bound below)
    lea     rdi, [rel str_assistant]
    mov     esi, 9
    lea     rdx, [rel role_scratch + 32]
    mov     ecx, 9                      ; max_toks>=len (9>8!): BPE clamps len
    call    tok_encode_bpe
    cmp     rax, 8
    jbe     .asst_n_ok
    mov     eax, 8                      ; cap: reserved suffix room assumes <=8
.asst_n_ok:
    mov     [rel role_asst_n], rax

    mov     rax, [rel ctx_save]
    ; Prefix: <|im_start|> BPE("user") \n
    mov     edx, [rax + CTX_IM_START]
    mov     [r13 + 0], edx
    xor     r9d, r9d                    ; i = 0 (prefix cursor, in tokens)
.prefix_user_lp:
    cmp     r9, [rel role_user_n]
    jae     .prefix_user_done
    lea     rcx, [rel role_scratch]
    mov     edx, [rcx + r9*4]
    lea     rcx, [r9 + 1]
    mov     [r13 + rcx*4], edx
    inc     r9
    jmp     .prefix_user_lp
.prefix_user_done:
    lea     rcx, [r9 + 1]               ; count after im_start + user pieces
    mov     edx, [rax + CTX_NL]
    mov     [r13 + rcx*4], edx
    inc     rcx                         ; rcx = prefix count

    ; Encode user message into out_toks + rcx, leaving suffix room:
    ; suffix = im_end + nl + im_start + assistant(<=8) + nl [+ think 4] = 16
    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length
    mov     rsi, rax                    ; len = prompt byte length
    mov     [rel prefix_save], rcx      ; r9 is caller-saved: BPE clobbers it
    ; Encode into static scratch with max_toks=len (BPE clamps len to
    ; max_toks, so max_toks must cover the BYTE length). Scratch is capped:
    ; prompts longer than the scratch buffer are encoded truncated to the
    ; first USER_SCRATCH_TOKENS bytes (bounded, never overflows out_toks);
    ; the copy below is room-checked against max_toks.
    cmp     rsi, USER_SCRATCH_TOKENS
    jbe     .user_scratch_ok
    mov     rsi, USER_SCRATCH_TOKENS
.user_scratch_ok:
    lea     rdx, [rel user_scratch]
    mov     rcx, rsi                    ; max_toks = len (never truncates)
    call    tok_encode_bpe
    mov     r10, [rel prefix_save]
    add     r10, rax                    ; total = prefix + user toks
    mov     rax, r14
    sub     rax, r10
    cmp     rax, 12                     ; need im_end,nl,im_start,asst(<=8),nl
    jb      .suffix_ovf
    ; copy user_scratch[0..n) -> out_toks + prefix
    mov     rax, r10
    sub     rax, [rel prefix_save]     ; n user toks
    mov     [rel tok_count_save], rax
    xor     r9d, r9d                    ; j = 0
.user_copy_lp:
    cmp     r9, [rel tok_count_save]
    jae     .user_copy_done
    lea     rcx, [rel user_scratch]
    mov     edx, [rcx + r9*4]
    mov     rcx, [rel prefix_save]
    add     rcx, r9
    mov     [r13 + rcx*4], edx
    inc     r9
    jmp     .user_copy_lp
.user_copy_done:
    jmp     .suffix_recheck_done
.suffix_ovf:
    xor     eax, eax                    ; cannot fit suffix: report 0 tokens
    jmp     .done
.suffix_recheck_done:
    mov     rcx, r10                     ; rcx = prefix + user count
    mov     rax, [rel ctx_save]
    ; Suffix: <|im_end|> \n <|im_start|> BPE("assistant") \n
    mov     edx, [rax + CTX_IM_END]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [rax + CTX_NL]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [rax + CTX_IM_START]
    mov     [r13 + rcx*4 + 8], edx
    add     rcx, 3
    xor     r9d, r9d
.suffix_asst_lp:
    cmp     r9, [rel role_asst_n]
    jae     .suffix_asst_done
    lea     rax, [rel role_scratch + 32]
    mov     edx, [rax + r9*4]
    mov     rax, [rel ctx_save]
    mov     [r13 + rcx*4], edx
    inc     rcx
    inc     r9
    jmp     .suffix_asst_lp
.suffix_asst_done:
    mov     edx, [rax + CTX_NL]
    mov     [r13 + rcx*4], edx
    inc     rcx

    ; think_mode==0 and think present: empty block <think> NL2 </think> NL2.
    ; Think-absent models (TOK_ABSENT) skip it in BOTH modes. NL2 absent ->
    ; BPE("\n\n") fallback pieces (scratch+64, <=2 toks).
    test    rbx, rbx
    jnz     .ret_cnt
    cmp     dword [rax + CTX_THINK_START], TOK_ABSENT
    je      .ret_cnt
    mov     edx, [rax + CTX_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    inc     rcx
    cmp     dword [rax + CTX_NL2], TOK_ABSENT
    je      .think_nl2_fallback
    mov     edx, [rax + CTX_NL2]
    mov     [r13 + rcx*4], edx
    inc     rcx
    jmp     .think_end_blk
.think_nl2_fallback:
    mov     [rel tok_count_save], rcx   ; BPE clobbers caller-saved regs
    lea     rdi, [rel str_nl2]
    mov     esi, 2
    lea     rdx, [rel role_scratch + 64]
    mov     ecx, 2                      ; max_toks>=len
    call    tok_encode_bpe
    mov     [rel role_nl2_n], rax
    mov     rcx, [rel tok_count_save]
    test    rax, rax
    jz      .think_end_blk
    lea     rax, [rel role_scratch + 64]
    mov     edx, [rax]
    mov     [r13 + rcx*4], edx
    inc     rcx
    cmp     qword [rel role_nl2_n], 2
    jb      .think_end_blk
    mov     edx, [rax + 4]
    mov     [r13 + rcx*4], edx
    inc     rcx
    jmp     .think_end_blk
.think_end_blk:
    mov     rax, [rel ctx_save]
    mov     edx, [rax + CTX_THINK_END]
    mov     [r13 + rcx*4], edx
    inc     rcx
    mov     rax, [rel ctx_save]         ; BPE may have clobbered rax
    cmp     dword [rax + CTX_NL2], TOK_ABSENT
    je      .think_nl2_fallback2
    mov     edx, [rax + CTX_NL2]
    mov     [r13 + rcx*4], edx
    inc     rcx
    jmp     .ret_cnt
.think_nl2_fallback2:
    cmp     qword [rel role_nl2_n], 0
    je      .ret_cnt
    lea     rax, [rel role_scratch + 64]
    mov     edx, [rax]
    mov     [r13 + rcx*4], edx
    inc     rcx
    cmp     qword [rel role_nl2_n], 2
    jb      .ret_cnt
    mov     edx, [rax + 4]
    mov     [r13 + rcx*4], edx
    inc     rcx

.ret_cnt:
    mov     rax, rcx
    jmp     .done
.ret_zero_chat:
    xor     eax, eax
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
str_user:       db "user"
str_assistant:  db "assistant"
str_nl2:        db 10, 10

section .bss
ctx_save:       resq 1
role_user_n:    resq 1
role_asst_n:    resq 1
role_nl2_n:     resq 1
prefix_save:    resq 1
tok_count_save: resq 1
user_scratch:   resd 8192
role_scratch:   resd 32                 ; user[4] @0, assistant[8] @32, nl2[2] @64

section .text
; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    cmp     r8d, edx
    jbe     .ret                        ; empty, or end < start (would wrap the length)
    sub     r8, rdx                     ; byte length
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    jc      .ret
    mov     rcx, rsi
    add     rcx, r8
    jc      .ret
    cmp     rcx, [rax + CTX_TOK_BYTES_END]
    ja      .ret
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret
