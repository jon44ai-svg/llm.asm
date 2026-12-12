; ============================================================================
; constants.inc — Linux x86-64 syscalls, .asmbin header layout, Runtime struct
; Pure x86-64 NASM assembly (zero libc, zero external dependencies)
; ============================================================================

; --- Linux x86-64 syscall numbers ---
%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_fstat           5
%define SYS_mmap            9
%define SYS_munmap          11
%define SYS_clone           56
%define SYS_exit            60
%define SYS_futex           202
%define SYS_clock_gettime   228
%define SYS_exit_group      231
%define SYS_openat          257

; --- Linux file / mmap / clone / futex constants ---
%define AT_FDCWD            -100
%define O_RDONLY            0
%define O_WRONLY_CREAT_TR   0x241       ; O_WRONLY | O_CREAT | O_TRUNC
%define MODE_0644           0o644
%define PROT_READ           1
%define PROT_RW             3           ; PROT_READ | PROT_WRITE
%define MAP_PRIVATE         2
%define MAP_PRIV_ANON       0x22        ; MAP_PRIVATE | MAP_ANONYMOUS
%define CLOCK_MONOTONIC     1

; CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD
%define CLONE_THREAD_FLAGS  0x00010F00
%define FUTEX_WAIT_PRIVATE  128
%define FUTEX_WAKE_PRIVATE  129
%define FUTEX_WAKE_ALL      0x7FFFFFFF

; struct stat (x86-64 Linux): st_size at offset 48, total size 144
%define STAT_SIZE           144
%define STAT_ST_SIZE        48

; --- .asmbin Header Offsets (128 bytes base; WS5 extension to 256) ---
%define ASMBIN_MAGIC        0x4C4D5341  ; "ASML"
%define ASMBIN_VERSION      1
%define ASMBIN_VERSION_V2   2
%define ASMBIN_VERSION_V3   3           ; verbatim GGUF Q4_K/Q6_K packed blocks
%define HDR_FLAG_TIED_EMB   1
%define HDR_FLAG_QK_NORM    2
%define HDR_FLAG_FP16_SCALES 4
%define HDR_FLAG_KQUANT     8           ; v3: native Q4_K/Q6_K (see matmul.asm v3)
%define HDR_FLAG_SPECIALS   16          ; WS5: header extension bytes 128..155
                                        ; carry {im_start,im_end,think_start,
                                        ; think_end,nl,nl2} u32; EOS stays at
                                        ; HDR_EOS_1/2. Absent id = 0xFFFFFFFF.

%define HDR_MAGIC           0
%define HDR_VERSION         4
%define HDR_DIM             8
%define HDR_HIDDEN_DIM      12
%define HDR_N_LAYERS        16
%define HDR_N_HEADS         20
%define HDR_N_KV_HEADS      24
%define HDR_HEAD_DIM        28
%define HDR_VOCAB_SIZE      32
%define HDR_MAX_SEQ_LEN     36
%define HDR_RMS_EPS         40
%define HDR_ROPE_THETA      44
%define HDR_EOS_1           48
%define HDR_EOS_2           52
%define HDR_HT_MASK         56
%define HDR_FLAGS           60
%define HDR_OFF_TOKENIZER   64
%define HDR_OFF_EMBED       72
%define HDR_OFF_LAYERS      80
%define HDR_LAYER_STRIDE    88
%define HDR_OFF_FINAL_NORM  96
%define HDR_FILE_SIZE       104
%define HDR_OFF_LM_HEAD     112      ; v1/v2: uint64 lm_head offset (unused,
                                   ; tied embeddings); 120..127 reserved.
                                   ; v3: uint64 offset of the kind table:
                                   ;   byte 0      = embed/lm_head type tag
                                   ;   bytes 1..2L = per-layer uint16 tag words
                                   ;     (L = n_layers), bits [2i..2i+1] =
                                   ;     matrix i tag (q,k,v,o,gate,up,down)
                                   ; Tags: 0/1=Q8_0 split rows (activations by
                                   ;       build FAST_Q8), 2=Q4_K packed,
                                   ;       3=Q6_K packed. 120..127 zero.
                                   ; WS2 extension (additive, frozen-compatible):
                                   ; tags 4=Q5_K, 5=Q2_K, 6=Q3_K packed do not fit
                                   ; the 2-bit layer fields, so WS2 homogeneous
                                   ; files carry the tag ONLY in byte 0 and write
                                   ; every layer word as 0x0000; loader treats
                                   ; field 0 as "use byte-0 tag" for dispatch and
                                   ; stride. Legacy 2/3 files are unaffected.

; --- WS5 header extension (bytes 128..155, gated by HDR_FLAG_SPECIALS) ---
; Written only when the flag is set; legacy v1/v2/v3 files are flag-clear and
; the loader falls back to the TOK_* Qwen3 constants below. Bytes 156..255 are
; reserved zero. EOS ids are NOT duplicated here (HDR_EOS_1/2 at 48..55).
%define HDR_SPECIALS_IM_START   128     ; u32 <|im_start|>   (required, < vocab)
%define HDR_SPECIALS_IM_END     132     ; u32 <|im_end|>     (required, < vocab, != im_start)
%define HDR_SPECIALS_THINK_START 136    ; u32 <think>        (0xFFFFFFFF = absent)
%define HDR_SPECIALS_THINK_END  140     ; u32 </think>       (0xFFFFFFFF = absent; both-or-neither)
%define HDR_SPECIALS_NL         144     ; u32 newline piece  (required, < vocab)
%define HDR_SPECIALS_NL2        148     ; u32 "\n\n" piece   (0xFFFFFFFF = absent)
%define HDR_SPECIALS_FLAGS      152     ; u32 reserved (0 this revision)
%define HDR_SPECIALS_SIZE       256     ; required file_size when flag set
%define TOK_ABSENT              0xFFFFFFFF

; --- Tokenizer Section Header Offsets (relative to base + off_tokenizer) ---
%define TOKH_OFF_B2T        0
%define TOKH_OFF_OFFSETS    8
%define TOKH_OFF_BYTES      16
%define TOKH_OFF_HT         24

; Merge hash table entry (16 bytes): { uint64 key, uint32 merged_id, uint32 rank }
%define HT_KEY              0
%define HT_MERGED           8
%define HT_RANK             12
%define HT_EMPTY_RANK       0xFFFFFFFF
%define HT_SHIFT            45          ; 64 - 19 (524,288 slots)
%define FIB_MULT_64         0x9E3779B97F4A7C15

; --- Qwen3 Chat Template Special Token IDs ---
%define TOK_ENDOFTEXT       151643
%define TOK_IM_START        151644
%define TOK_IM_END          151645
%define TOK_THINK_START     151667
%define TOK_THINK_END       151668
%define TOK_USER            872
%define TOK_ASSISTANT       77091
%define TOK_NL              198
%define TOK_NL2             271

; --- Limits ---
%define MAX_THREADS         64
%define WORKER_STACK_SIZE   65536
%define MAX_PROMPT_TOKENS   8192
%define MAX_GEN_TOKENS      8192
; quantize_x_q8_0 writes a static buffer of this many int8s.
; Must match Q8_MAX_K in matmul.asm and the Qwen3 export (K <= 3072).
%define Q8_MAX_K            16384
; export_weights.py HT_BITS=19. A different mask makes the BPE probe wrap or spin.
%define HT_SLOT_MASK        524287
%define HT_BYTES            8388608          ; (HT_SLOT_MASK+1) * 16

; --- Runtime Context Struct (g_ctx, CTX_SIZE bytes in .bss) ---
%define CTX_MMAP_BASE       0
%define CTX_MMAP_SIZE       8
%define CTX_ARENA_BASE      16
%define CTX_ARENA_SIZE      24

%define CTX_B2T_PTR         32
%define CTX_TOK_OFFS_PTR    40
%define CTX_TOK_BYTES_PTR   48
%define CTX_HT_PTR          56
%define CTX_EMB_PTR         64
%define CTX_LM_HEAD_PTR     72
%define CTX_LAYERS_PTR      80
%define CTX_FINAL_NORM_PTR  88

%define CTX_DIM             96
%define CTX_HIDDEN_DIM      104
%define CTX_N_LAYERS        112
%define CTX_N_HEADS         120
%define CTX_N_KV_HEADS      128
%define CTX_HEAD_DIM        136
%define CTX_Q_DIM           144
%define CTX_KV_DIM          152
%define CTX_VOCAB_SIZE      160
%define CTX_MAX_SEQ         168
%define CTX_LAYER_STRIDE    176
%define CTX_HT_MASK         184
%define CTX_EOS_1           192
%define CTX_EOS_2           200
%define CTX_RMS_EPS         208         ; float32 (4B)
%define CTX_ROPE_THETA      212         ; float32 (4B)

; Scratch & KV-cache pointers (inside mmap arena)
%define CTX_BUF_X           216
%define CTX_BUF_XB          224
%define CTX_BUF_Q           232
%define CTX_BUF_K           240
%define CTX_BUF_V           248
%define CTX_BUF_ATT_OUT     256
%define CTX_BUF_ATT_SCR     264
%define CTX_BUF_GATE        272
%define CTX_BUF_UP          280
%define CTX_BUF_LOGITS      288
%define CTX_BUF_XQ          296
%define CTX_BUF_XS          304
%define CTX_BUF_INV_FREQ    312
%define CTX_BUF_COS         320
%define CTX_BUF_SIN         328
%define CTX_BUF_K_CACHE     336
%define CTX_BUF_V_CACHE     344
%define CTX_BUF_PROMPT      352
%define CTX_BUF_GEN         360
%define CTX_BUF_PROBS       368
%define CTX_FP16_SCALES     376         ; uint32: 0 = v1 fp32 scales, 1 = v2 fp16 scales
%define CTX_SCALE_SHIFT     380         ; uint32: 3 = fp32 (K>>3), 4 = fp16 (K>>4)
%define CTX_TOK_BYTES_END   384         ; one past the last byte of the mapped file
%define CTX_WEIGHT_KIND     392         ; uint32: 0 = Q8_0 model (v1/v2),
                                        ;         1 = v3 K-quant (Q4_K/Q6_K)
%define CTX_EMB_TAG         396         ; uint32 embed type tag (v3)
%define CTX_LAY_KINDS       400         ; ptr: per-layer uint16 matrix-tag words (v3)
%define CTX_QK_NORM         408         ; uint32: 1 = per-layer q/k RMSNorm present (HDR_FLAG_QK_NORM;
                                        ;         WS4 appended at the then-current CTX_SIZE)
; WS5 specials (appended after WS4's CTX_QK_NORM slot; both append-only).
; Always populated by the loader: carried header ids when HDR_FLAG_SPECIALS
; is set, else the TOK_* Qwen3 constants.
%define CTX_IM_START        416         ; uint32 <|im_start|>
%define CTX_IM_END          420         ; uint32 <|im_end|>
%define CTX_THINK_START     424         ; uint32 <think> (TOK_ABSENT = none)
%define CTX_THINK_END       428         ; uint32 </think> (TOK_ABSENT = none)
%define CTX_NL              432         ; uint32 newline piece
%define CTX_NL2             436         ; uint32 "\n\n" piece (TOK_ABSENT = none)
%define CTX_SIZE            440
