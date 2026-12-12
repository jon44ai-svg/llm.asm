; ============================================================================
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
;
; Implements exact Qwen3 architecture:
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef BARE_METAL
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
%endif
extern sys_mmap_anon
extern sys_munmap

extern init_rope_freqs
extern compute_rope_cs
extern rope_apply_avx2
extern rmsnorm_avx2
extern softmax_avx2
extern silu_mul_avx2
extern vec_add_avx2

extern matmul_set_fp16
extern dequant_row_q8_0
extern dequant_row_q4k
extern dequant_row_q6k
extern dequant_row_q5k
extern dequant_row_q2k
extern dequant_row_q3k
extern dot_f32_avx2
extern saxpy_f32_avx2

extern tp_matmul_q8_0
extern tp_matmul_kquant
%if FAST_Q8
extern tp_gqa_attn
%endif

section .text

global g_ctx
global model_init
global model_free
global transformer_forward
%if FAST_Q8
global gqa_attn_range
%endif

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap
%endif

    mov     r13, r14                    ; full mmap length (munmap); r14 may shrink
    ; Do not read a header that is not fully inside the mapping.
    cmp     r14, 128
    jb      .err_bad_hdr

    ; Verify header magic and version (v1 fp32 scales, v2 fp16 scales,
    ; v3 verbatim GGUF Q4_K/Q6_K packed blocks + kind table)
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V3
    jne     .err_bad_hdr
    ; --- v3 gate: KQUANT flag required; kind=1; fp16 scales for any Q8_0
    ; tensors (exporter never emits Q8_0 in v3, but stay defensive).
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_KQUANT
    jz      .err_bad_hdr
    mov     dword [rbx + CTX_WEIGHT_KIND], 1
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4
    mov     edi, 1
    call    matmul_set_fp16
    jmp     .ver_done
.ver_ok:
    mov     dword [rbx + CTX_WEIGHT_KIND], 0
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16
.ver_done:
    ; QK-Norm presence (HDR_FLAG_QK_NORM) -> CTX_QK_NORM for recipe/3c gates.
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_QK_NORM
    setnz   cl
    mov     [rbx + CTX_QK_NORM], ecx

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Trust the header's own file size only when it fits in what was mapped.
    mov     rax, [r15 + HDR_FILE_SIZE]
    cmp     rax, 128
    jb      .err_bad_hdr
    cmp     rax, r14
    ja      .err_bad_hdr
    mov     r14, rax
    mov     [rbx + CTX_MMAP_SIZE], r14
    mov     rax, r15
    add     rax, r14
    jc      .err_bad_hdr
    mov     [rbx + CTX_TOK_BYTES_END], rax

    ; Load scalar dimensions from header. K that reaches quantize_x_q8_0
    ; (dim, hidden, q_dim) must be a non-zero multiple of 32 and <= Q8_MAX_K.
    mov     eax, [r15 + HDR_DIM]
    test    eax, eax
    jz      .err_bad_hdr
    cmp     rax, Q8_MAX_K
    ja      .err_bad_hdr
    test    al, 31
    jnz     .err_bad_hdr
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    test    eax, eax
    jz      .err_bad_hdr
    cmp     rax, Q8_MAX_K
    ja      .err_bad_hdr
    test    al, 31
    jnz     .err_bad_hdr
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    test    eax, eax
    jz      .err_bad_hdr
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    test    eax, eax
    jz      .err_bad_hdr
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    test    eax, eax
    jz      .err_bad_hdr
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    test    eax, eax
    jz      .err_bad_hdr
    cmp     rax, Q8_MAX_K
    ja      .err_bad_hdr
    test    al, 31
    jnz     .err_bad_hdr
    mov     [rbx + CTX_HEAD_DIM], rax

    ; n_heads must be a positive multiple of n_kv_heads (GQA ratio >= 1).
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    test    rdx, rdx
    jnz     .err_bad_hdr
    test    rax, rax
    jz      .err_bad_hdr

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    mul     qword [rbx + CTX_HEAD_DIM]
    test    rdx, rdx
    jnz     .err_bad_hdr
    cmp     rax, Q8_MAX_K
    ja      .err_bad_hdr
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    mul     qword [rbx + CTX_HEAD_DIM]
    test    rdx, rdx
    jnz     .err_bad_hdr
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    test    eax, eax
    jz      .err_bad_hdr
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    eax, eax
    jz      .err_bad_hdr
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    test    rax, rax
    jz      .err_bad_hdr
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    cmp     eax, HT_SLOT_MASK
    jne     .err_bad_hdr
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    mov     [rbx + CTX_EOS_2], rax

    ; --- WS5 specials: flag-gated header extension (bytes 128..155) -------
    ; Stores are dword (eax/ecx): the CTX fields are packed u32, a 64-bit
    ; store would zero the neighbouring field.
    ; Flag set: require file_size >= 256, validate the six carried ids and
    ; store them. Flag clear (every pre-WS5 v1/v2/v3 file): store the Qwen3
    ; TOK_* constants. CTX_* are therefore always populated; consumers never
    ; branch on provenance. Sentinel 0xFFFFFFFF = absent (think pair and/or
    ; nl2); a half-present think pair is corruption. r14 = validated
    ; file_size here (set above from HDR_FILE_SIZE).
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_SPECIALS
    jz      .specials_fallback
    cmp     r14, HDR_SPECIALS_SIZE
    jb      .err_bad_hdr
    mov     eax, [r15 + HDR_SPECIALS_IM_START]
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    mov     [rbx + CTX_IM_START], eax
    mov     eax, [r15 + HDR_SPECIALS_IM_END]
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    cmp     eax, [rbx + CTX_IM_START]
    je      .err_bad_hdr
    mov     [rbx + CTX_IM_END], eax
    mov     eax, [r15 + HDR_SPECIALS_NL]
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    mov     [rbx + CTX_NL], eax
    mov     eax, [r15 + HDR_SPECIALS_THINK_START]
    mov     ecx, [r15 + HDR_SPECIALS_THINK_END]
    cmp     eax, TOK_ABSENT
    je      .think_absent
    cmp     ecx, TOK_ABSENT
    je      .err_bad_hdr
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    mov     r8d, ecx
    cmp     r8, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
    mov     [rbx + CTX_THINK_START], eax
    mov     [rbx + CTX_THINK_END], ecx
    jmp     .think_done
.think_absent:
    cmp     ecx, TOK_ABSENT
    jne     .err_bad_hdr
    mov     dword [rbx + CTX_THINK_START], TOK_ABSENT
    mov     dword [rbx + CTX_THINK_END], TOK_ABSENT
.think_done:
    mov     eax, [r15 + HDR_SPECIALS_NL2]
    cmp     eax, TOK_ABSENT
    je      .nl2_done
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .err_bad_hdr
.nl2_done:
    mov     [rbx + CTX_NL2], eax
    jmp     .specials_done
.specials_fallback:
    mov     dword [rbx + CTX_IM_START], TOK_IM_START
    mov     dword [rbx + CTX_IM_END], TOK_IM_END
    mov     dword [rbx + CTX_THINK_START], TOK_THINK_START
    mov     dword [rbx + CTX_THINK_END], TOK_THINK_END
    mov     dword [rbx + CTX_NL], TOK_NL
    mov     dword [rbx + CTX_NL2], TOK_NL2
.specials_done:
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax

    ; --- v3 extra gates + kind-table resolution ------------------------------
    ; Packed kernels require dim/hidden/q_dim multiples of 256; every matrix
    ; tag must be homogeneous (one tag for all layers, else fixed-stride
    ; walking breaks) and in {2,3} (Q8_0 rejected: v3 is packed-only);
    ; embed tag in {2,3}; kind table must lie inside the file.
    ; r15 = mmap base, r14 = validated file size at this point.
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    je      .v3_done
    mov     rax, [rbx + CTX_DIM]
    test    al, 255
    jnz     .err_bad_hdr
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    test    al, 255
    jnz     .err_bad_hdr
    mov     rax, [rbx + CTX_Q_DIM]
    test    al, 255
    jnz     .err_bad_hdr
    mov     rax, [r15 + HDR_OFF_LM_HEAD]      ; kind table offset (v3)
    cmp     rax, r14
    jae     .err_bad_hdr
    add     rax, r15
    jc      .err_bad_hdr
    mov     r11, [rbx + CTX_N_LAYERS]
    add     r11, r11
    add     r11, 1                            ; 1 + 2L bytes
    call    span_in_file                    ; rax=ptr, r15=base, r14=size
    jc      .err_bad_hdr
    mov     [rbx + CTX_LAY_KINDS], rax
    movzx   eax, byte [rax]
    cmp     eax, 2
    jb      .err_bad_hdr
    cmp     eax, 6
    ja      .err_bad_hdr
    mov     [rbx + CTX_EMB_TAG], eax
    ; WS2 encoding note: tags 4/5/6 (Q5_K/Q2_K/Q3_K) do not fit the frozen
    ; 2-bit layer fields, so WS2 homogeneous files carry the tag ONLY in the
    ; embed byte and write every layer word as 0x0000. Dispatch/stride sites
    ; treat field==0 as "use CTX_EMB_TAG" (legacy files never have field 0).
    mov     rcx, [rbx + CTX_LAY_KINDS]
    movzx   edx, word [rcx + 1]
    cmp     dword [rbx + CTX_EMB_TAG], 4
    jb      .v3_hom_lp                  ; legacy tags 2/3: 2-bit fields below
    ; WS2 (embed tag 4/5/6): every layer word must be 0x0000 (fields unused;
    ; kernel kind derives from CTX_EMB_TAG). Homogeneity still enforced.
    xor     r8d, r8d
.v3_ws2_lp:
    cmp     r8, [rbx + CTX_N_LAYERS]
    jae     .v3_done
    mov     eax, r8d
    shl     rax, 1
    movzx   eax, word [rcx + rax + 1]
    test    eax, eax
    jnz     .err_bad_hdr
    inc     r8
    jmp     .v3_ws2_lp
.v3_hom_lp:
    xor     r8d, r8d
.v3_hom_lp_again:
    cmp     r8, [rbx + CTX_N_LAYERS]
    jae     .v3_done
    mov     eax, r8d
    shl     rax, 1
    movzx   eax, word [rcx + rax + 1]
    cmp     eax, edx
    jne     .err_bad_hdr
    mov     r9d, eax
    xor     r10d, r10d
.v3_tag_lp:
    cmp     r10d, 7
    jae     .v3_tag_ok
    mov     r11d, r9d
    mov     ecx, r10d
    shl     ecx, 1
    shr     r11d, cl
    mov     rcx, [rbx + CTX_LAY_KINDS]
    and     r11d, 3
    cmp     r11d, 2
    jb      .err_bad_hdr
    cmp     r11d, 3
    ja      .err_bad_hdr
    inc     r10d
    jmp     .v3_tag_lp
.v3_tag_ok:
    inc     r8
    jmp     .v3_hom_lp_again
.v3_done:

    ; rax = absolute pointer, r11 = byte length, r15 = base, r14 = size.
    ; Carry set when the span is outside the mapping. Clobbers r10.

    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    cmp     rax, r14
    jae     .err_bad_hdr
    add     rax, r15                    ; tok_base
    jc      .err_bad_hdr
    mov     r8, rax
    mov     r11d, 32
    call    span_in_file
    jc      .err_bad_hdr

    mov     rax, [r8 + TOKH_OFF_B2T]
    add     rax, r8
    jc      .err_bad_hdr
    mov     r11d, 1024                  ; byte_to_tok[256]
    call    span_in_file
    jc      .err_bad_hdr
    mov     [rbx + CTX_B2T_PTR], rax

    mov     r11, [rbx + CTX_VOCAB_SIZE]
    inc     r11
    shl     r11, 2                      ; (vocab+1) * 4, vocab fits in uint32
    mov     rax, [r8 + TOKH_OFF_OFFSETS]
    add     rax, r8
    jc      .err_bad_hdr
    call    span_in_file
    jc      .err_bad_hdr
    mov     [rbx + CTX_TOK_OFFS_PTR], rax

    mov     rax, [r8 + TOKH_OFF_BYTES]
    add     rax, r8
    jc      .err_bad_hdr
    cmp     rax, r15
    jb      .err_bad_hdr
    mov     r10, rax
    sub     r10, r15
    cmp     r10, r14
    ja      .err_bad_hdr
    mov     [rbx + CTX_TOK_BYTES_PTR], rax

    mov     rax, [r8 + TOKH_OFF_HT]
    add     rax, r8
    jc      .err_bad_hdr
    mov     r11, HT_BYTES
    call    span_in_file
    jc      .err_bad_hdr
    mov     [rbx + CTX_HT_PTR], rax

    ; Row strides for the three K values. v3: EVERY matrix (embed included)
    ; is packed with the SAME per-256-block byte size (144*tag2 | 210*tag3),
    ; so all K-strides scale identically: stride(K) = K/256 * blk_bytes.
    ; Homogeneous tags (validated above) make this exact.
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    jne     .stride_v3
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     r9, [rbx + CTX_DIM]
    mov     r10, r9
    shr     r10, cl
    add     r9, r10                     ; dim_stride
    mov     rax, [rbx + CTX_Q_DIM]
    mov     r10, rax
    shr     r10, cl
    add     rax, r10
    mov     r12, rax                    ; q_stride (r12's max_seq override is consumed)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mov     r10, rax
    shr     r10, cl
    add     rax, r10                    ; hidden_stride in rax

    mov     r8, rax                     ; hidden_stride
    jmp     .stride_done
.stride_v3:
    ; r12 = q_stride, r9 = dim_stride, r8 = hidden_stride (packed)
    mov     rax, [rbx + CTX_LAY_KINDS]
    movzx   ecx, word [rax + 1]         ; layer-0 tag word (homogeneous)
    and     ecx, 3                      ; q_proj tag -> blk_bytes selector
    test    ecx, ecx
    jnz     .stride_tag_ok
    mov     ecx, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.stride_tag_ok:
    mov     eax, ecx
    call    blk_bytes_of_tag            ; ecx = blk_bytes (rax preserved)
.stride_blk_ok:
    mov     r9, [rbx + CTX_DIM]
    shr     r9, 8
    imul    r9, rcx                     ; dim_stride
    mov     rax, [rbx + CTX_Q_DIM]
    shr     rax, 8
    imul    rax, rcx
    mov     r12, rax                    ; q_stride
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shr     rax, 8
    imul    rax, rcx
    mov     r8, rax                     ; hidden_stride
.stride_done:
    mov     r11, [rbx + CTX_VOCAB_SIZE]
    mov     rax, r9
    mul     r11
    test    rdx, rdx
    jnz     .err_bad_hdr
    mov     r11, rax                    ; embed bytes
    mov     rax, [r15 + HDR_OFF_EMBED]
    cmp     rax, r14
    jae     .err_bad_hdr
    add     rax, r15
    jc      .err_bad_hdr
    call    span_in_file
    jc      .err_bad_hdr
    mov     [rbx + CTX_EMB_PTR], rax

    ; Minimum one-layer payload (pad64 is a no-op when row strides are 64-aligned).
    mov     r11, [rbx + CTX_DIM]
    add     r11, r11
    cmp     dword [rbx + CTX_QK_NORM], 0
    je      .minpay_norms_done
    add     r11, [rbx + CTX_HEAD_DIM]
    add     r11, [rbx + CTX_HEAD_DIM]
.minpay_norms_done:
    shl     r11, 2
    mov     rax, [rbx + CTX_Q_DIM]
    mul     r9
    test    rdx, rdx
    jnz     .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    mov     rax, [rbx + CTX_KV_DIM]
    mul     r9
    test    rdx, rdx
    jnz     .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    mov     rax, [rbx + CTX_DIM]
    mul     r12
    test    rdx, rdx
    jnz     .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mul     r9
    test    rdx, rdx
    jnz     .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    mov     rax, r8                     ; hidden_stride
    mul     qword [rbx + CTX_DIM]
    test    rdx, rdx
    jnz     .err_bad_hdr
    add     r11, rax
    jc      .err_bad_hdr
    cmp     r11, [rbx + CTX_LAYER_STRIDE]
    ja      .err_bad_hdr

    mov     rax, [rbx + CTX_LAYER_STRIDE]
    mul     qword [rbx + CTX_N_LAYERS]
    test    rdx, rdx
    jnz     .err_bad_hdr
    mov     r11, rax
    mov     rax, [r15 + HDR_OFF_LAYERS]
    cmp     rax, r14
    jae     .err_bad_hdr
    add     rax, r15
    jc      .err_bad_hdr
    call    span_in_file
    jc      .err_bad_hdr
    mov     [rbx + CTX_LAYERS_PTR], rax

    mov     r11, [rbx + CTX_DIM]
    shl     r11, 2
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    cmp     rax, r14
    jae     .err_bad_hdr
    add     rax, r15
    jc      .err_bad_hdr
    call    span_in_file
    jc      .err_bad_hdr
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        add     rbp, 63
        jc      .err_bad_hdr
        and     rbp, -64
        mov     [rbx + %1], rbp
        add     rbp, %2
        jc      .err_bad_hdr
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_Q, rax
    mov     rax, [rbx + CTX_KV_DIM]
    mov     rcx, rax
    shr     rcx, 62
    jnz     .err_bad_hdr
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    mul     qword [rbx + CTX_MAX_SEQ]
    test    rdx, rdx
    jnz     .err_bad_hdr
    mov     rcx, rax
    shr     rcx, 62
    jnz     .err_bad_hdr
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4 (vocab fits in uint32)
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= Q8_MAX_K)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

    ; KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
    mov     rax, [rbx + CTX_N_LAYERS]
    mul     qword [rbx + CTX_MAX_SEQ]
    test    rdx, rdx
    jnz     .err_bad_hdr
    mul     qword [rbx + CTX_KV_DIM]
    test    rdx, rdx
    jnz     .err_bad_hdr
    mov     rcx, rax
    shr     rcx, 62
    jnz     .err_bad_hdr
    shl     rax, 2
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax

    add     rbp, 63
    jc      .err_bad_hdr
    and     rbp, -64
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 20
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp

    ; Precompute exact FP64 RoPE inverse frequencies
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r13
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r13
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifndef BARE_METAL
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rax = absolute pointer, r11 = length, r15 = base, r14 = size.
; Carry set when the span is outside the mapping. Clobbers r10.
span_in_file:
    cmp     rax, r15
    jb      .no
    mov     r10, rax
    sub     r10, r15
    jc      .no
    add     r10, r11
    jc      .no
    cmp     r10, r14
    ja      .no
    clc
    ret
.no:
    stc
    ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm
    ;   [rsp + 40] = p_k_norm
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj
    ;   [rsp + 64] = p_k_proj
    ;   [rsp + 72] = p_v_proj
    ;   [rsp + 80] = p_o_proj
    ;   [rsp + 88] = p_gate_proj
    ;   [rsp + 96] = p_up_proj
    ;   [rsp + 104]= p_down_proj
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
    ;   [rsp + 120]= layer_kv_base_bytes (l * max_seq * kv_dim * 4)

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
    lea     rbx, [rel g_ctx]

    ; Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1

    mov     rax, [rbx + CTX_N_KV_HEADS]
    test    rax, rax
    jz      .done
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    test    rax, rax
    jz      .done
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: dequantize row token_id into buf_x (kind-aware)
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    jne     .emb_v3
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax                    ; emb_row_stride = dim + (dim >> scale_shift)
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
    call    dequant_row_q8_0
    jmp     .emb_done
.emb_v3:
    ; stride = dim/256 * blk_bytes(embed tag); dequant by tag
    mov     rax, [rbx + CTX_DIM]
    shr     rax, 8
    mov     eax, [rbx + CTX_EMB_TAG]
    push    rax
    push    rdi
    call    blk_bytes_of_tag            ; ecx = blk_bytes (rax restored below)
    pop     rdi
    pop     rax
    mov     rax, [rbx + CTX_DIM]
    shr     rax, 8
    imul    rax, rcx
.emb_stride_ok:
    imul    rdi, rax
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_DIM]
    cmp     dword [rbx + CTX_EMB_TAG], 3
    je      .emb_q6k
    cmp     dword [rbx + CTX_EMB_TAG], 4
    je      .emb_q5k
    cmp     dword [rbx + CTX_EMB_TAG], 5
    je      .emb_q2k
    cmp     dword [rbx + CTX_EMB_TAG], 6
    je      .emb_q3k
    call    dequant_row_q4k
    jmp     .emb_done
.emb_q6k:
    call    dequant_row_q6k
    jmp     .emb_done
.emb_q5k:
    call    dequant_row_q5k
    jmp     .emb_done
.emb_q2k:
    call    dequant_row_q2k
    jmp     .emb_done
.emb_q3k:
    call    dequant_row_q3k
.emb_done:

    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     r8,  [rsp + 0]              ; pos
    call    compute_rope_cs

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    ; Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; rax = in_norm + dim*4
    cmp     dword [rbx + CTX_QK_NORM], 0
    je      .no_qk_recipe
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    jmp     .recipe_post_done
.no_qk_recipe:
    mov     qword [rsp + 32], 0         ; unused when 3c is gated off
    mov     qword [rsp + 40], 0
.recipe_post_done:
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; Helper: row_stride(K). v1/v2 Q8_0: K + (K>>scale_shift). v3 packed:
    ; K/256 * blk_bytes (homogeneous: blk_bytes from layer-0 q_proj tag).
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    jne     .dim_stride_v3
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     r12, [rbx + CTX_DIM]
    mov     r13, r12
    shr     r13, cl
    add     r12, r13                    ; r12 = dim_stride (1152 v1 / 1088 v2)
    jmp     .dim_stride_done
.dim_stride_v3:
    mov     rcx, [rbx + CTX_LAY_KINDS]
    movzx   ecx, word [rcx + 1]
    and     ecx, 3
    test    ecx, ecx
    jnz     .blk_a_tag
    mov     ecx, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.blk_a_tag:
    push    rax                         ; rax = layer base (live!)
    mov     eax, ecx
    call    blk_bytes_of_tag
    pop     rax
.blk_a_ok:
    mov     r12, [rbx + CTX_DIM]
    shr     r12, 8
    imul    r12, rcx                    ; dim_stride (packed)
.dim_stride_done:

    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj [q_dim, dim]
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 64], rax             ; k_proj [kv_dim, dim]
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 72], rax             ; v_proj [kv_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj [dim, q_dim]
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    jne     .q_stride_v3
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     r13, [rbx + CTX_Q_DIM]
    mov     rdx, r13
    shr     rdx, cl
    add     r13, rdx                    ; q_dim_stride (2304 v1 / 2176 v2)
    jmp     .q_stride_done
.q_stride_v3:
    mov     rcx, [rbx + CTX_LAY_KINDS]
    movzx   ecx, word [rcx + 1]
    and     ecx, 3
    test    ecx, ecx
    jnz     .blk_b_tag
    mov     ecx, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.blk_b_tag:
    push    rax                         ; rax = cursor (live!)
    mov     eax, ecx
    call    blk_bytes_of_tag
    pop     rax
    mov     r13, [rbx + CTX_Q_DIM]
    shr     r13, 8
    imul    r13, rcx                    ; q_dim_stride (packed)
.q_stride_done:
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13

    ALIGN64 rax
    mov     [rsp + 88], rax             ; gate_proj [hidden_dim, dim]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 96], rax             ; up_proj [hidden_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; down_proj [dim, hidden_dim]

    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    je      .qkv_q8
    ; v3: homogeneous tags -> q_proj tag selects the kernel. v/k share the
    ; same packed layout (validated homogeneous) so one fused call is exact
    ; ONLY when q==k==v tags; exporter guarantees this for Q4_K_M (all Q4_K
    ; or all-Q6_K groups -- see export_gguf.py homogeneity check).
    mov     rax, [rbx + CTX_LAY_KINDS]
    mov     r9, [rsp + 16]
    shl     r9, 1
    movzx   r9d, word [rax + r9 + 1]
    and     r9d, 3
    test    r9d, r9d
    jnz     .tagf0
    mov     r9d, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.tagf0:
    add     r9, -1                      ; tag 2->kind 1 (Q4_K), 3->kind 2 (Q6_K)
    call    tp_matmul_kquant
    jmp     .qkv_done
.qkv_q8:
    call    tp_matmul_q8_0
.qkv_done:

    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    cmp     dword [rbx + CTX_QK_NORM], 0
    je      .knorm_done
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
    test    r13, r13
    jz      .qnorm_done
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp
.qnorm_done:

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
    test    r13, r13
    jz      .knorm_done
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]             ; k_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp
.knorm_done:

    ; --- 3d. Split-half RoPE on Q and K ---
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rdi, [rbx + CTX_BUF_K]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; --- 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim] ---
    ; layer_kv_base_bytes = l * max_seq * kv_dim * 4
    mov     rax, [rsp + 16]             ; l
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 120], rax

%if FAST_Q8
    ; Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    ; Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes (512)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride = max_seq * head_bytes
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r14                    ; pos_off = pos * head_bytes
    add     rax, rcx                    ; layer_kv_base + pos_off

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp

    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_kv_base
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
%else
    ; Legacy layout: cache[l, pos, kv_h, head_dim]
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; total byte offset into k_cache / v_cache

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; kv_bytes
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, rcx
    jae     .kv_copy_done
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_copy_done:

    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio
    cmp     dword [rsp + 116], 0
    je      .att_done
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; kv_h_bytes = kv_h * head_dim * 4
    mov     r13, rax                    ; r13 = kv_h_bytes

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, k_cache[l, t, kv_h]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, [rsp + 120]            ; layer_k_base
    add     r15, r13                    ; k_ptr for t = 0
    mov     rbp, [rbx + CTX_KV_DIM]
    shl     rbp, 2                      ; step per timestep t = kv_dim * 4

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2                ; xmm0 = dot
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]     ; * att_scale
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    softmax_avx2

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * v_cache[l, t, kv_h]
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, [rsp + 120]
    add     r15, r13                    ; v_ptr for t = 0
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
    mov     rdi, [rsp + 80]             ; o_proj
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    je      .o_q8
    mov     rax, [rbx + CTX_LAY_KINDS]
    mov     r9, [rsp + 16]
    shl     r9, 1
    movzx   r9d, word [rax + r9 + 1]
    shr     r9d, 6
    and     r9d, 3
    test    r9d, r9d
    jnz     .tagf1
    mov     r9d, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.tagf1:
    add     r9, -1                      ; tag->kind (2->1 Q4_K, 3->2 Q6_K)
    call    tp_matmul_kquant
    jmp     .o_done
.o_q8:
    call    tp_matmul_q8_0
.o_done:

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 48]             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim (6144)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    je      .gu_q8
    mov     rax, [rbx + CTX_LAY_KINDS]
    mov     r9, [rsp + 16]
    shl     r9, 1
    movzx   r9d, word [rax + r9 + 1]
    shr     r9d, 8
    and     r9d, 3
    test    r9d, r9d
    jnz     .tagf2
    mov     r9d, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.tagf2:
    add     r9, -1                      ; tag->kind (2->1 Q4_K, 3->2 Q6_K)
    call    tp_matmul_kquant
    jmp     .gu_done
.gu_q8:
    call    tp_matmul_q8_0
.gu_done:

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2

    ; down_proj + residual
    mov     rdi, [rsp + 104]            ; down_proj
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    je      .down_q8
    mov     rax, [rbx + CTX_LAY_KINDS]
    mov     r9, [rsp + 16]
    shl     r9, 1
    movzx   r9d, word [rax + r9 + 1]
    shr     r9d, 12
    and     r9d, 3
    test    r9d, r9d
    jnz     .tagf3
    mov     r9d, [rbx + CTX_EMB_TAG]    ; WS2: field 0 -> embed tag
.tagf3:
    add     r9, -1                      ; tag->kind (2->1 Q4_K, 3->2 Q6_K)
    call    tp_matmul_kquant
    jmp     .down_done
.down_q8:
    call    tp_matmul_q8_0
.down_done:

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + tied LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, [rbx + CTX_EMB_PTR]    ; tied embeddings!
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    cmp     dword [rbx + CTX_WEIGHT_KIND], 0
    je      .lm_q8
    mov     r9d, [rbx + CTX_EMB_TAG]
    add     r9, -1                      ; tag 2->kind 1, tag 3->kind 2
    call    tp_matmul_kquant
    jmp     .lm_done
.lm_q8:
    call    tp_matmul_q8_0
.lm_done:

.done:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_kv_base, rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
    ; [rsp + 0]  = layer_kv_base
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * head_dim * 4)

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes (step per t = 512B contiguous!)
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, rbp
    mov     [rsp + 32], rax             ; kv_head_stride

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done

    ; kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
    cmp     dword [rsp + 20], 0
    je      .h_done
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .sc_lp

.sc_done:
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    softmax_avx2
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.z_lp:
    cmp     rax, rbp
    jae     .v_acc
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .z_lp

.v_acc:
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, r13
    xor     ecx, ecx
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .v_lp

.h_next:
    inc     r12
    jmp     .h_lp

.h_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

section .rodata
align 4
t_one: dd 1.0

section .bss
alignb 64
g_ctx: resb CTX_SIZE

section .text
    ; blk_bytes(tag) -> ecx. Tags: 2=Q4_K 144, 3=Q6_K 210, 4=Q5_K 176,
    ; 5=Q2_K 84, 6=Q3_K 110 (bytes per 256 elems). Falls through with ecx=144
    ; for tag 2. Input eax=tag.
blk_bytes_of_tag:
    push    rax
    cmp     eax, 3
    je      .bb_q6k
    cmp     eax, 4
    je      .bb_q5k
    cmp     eax, 5
    je      .bb_q2k
    cmp     eax, 6
    je      .bb_q3k
    mov     ecx, 144                    ; tag 2 (Q4_K)
    pop     rax
    ret
.bb_q6k:
    mov     ecx, 210
    pop     rax
    ret
.bb_q5k:
    mov     ecx, 176
    pop     rax
    ret
.bb_q2k:
    mov     ecx, 84
    pop     rax
    ret
.bb_q3k:
    mov     ecx, 110
    pop     rax
    ret

