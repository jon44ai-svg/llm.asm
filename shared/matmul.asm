; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dot_f32_avx2
global saxpy_f32_avx2
global matmul_q4k_range
global matmul_q6k_range
global dequant_row_q4k
global dequant_row_q6k
global matmul_q5k_range
global matmul_q2k_range
global matmul_q3k_range
global dequant_row_q5k
global dequant_row_q2k
global dequant_row_q3k

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    cmp     rsi, Q8_MAX_K
    jbe     .k_cap_ok
    mov     rsi, Q8_MAX_K               ; never store past q8_xq / q8_xs
.k_cap_ok:
    and     rsi, -32                    ; whole 32-wide blocks only
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32
    lea     r9, [rel q8_xq]
    lea     r10, [rel q8_xs]

    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    vbroadcastss ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul.
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm12, qword [rcx + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm13, qword [rcx + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm14, qword [rcx + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vpmovsxbd ymm15, qword [rcx + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s01_ok:
    vfmadd231ps ymm0, ymm8,  ymm9
    vfmadd231ps ymm1, ymm12, ymm13

    ; --- Interleaved Rows 2 & 3 ---
    vpmovsxbd ymm8,  qword [rdx + r13]
    vpmovsxbd ymm12, qword [rsi + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rdx + r13 + 8]
    vpmovsxbd ymm13, qword [rsi + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rdx + r13 + 16]
    vpmovsxbd ymm14, qword [rsi + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rdx + r13 + 24]
    vpmovsxbd ymm15, qword [rsi + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s23_ok:
    vfmadd231ps ymm2, ymm8,  ymm9
    vfmadd231ps ymm3, ymm12, ymm13

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    vfmadd231ps ymm8, ymm9,  [r11 + r12 + 32]
    vfmadd231ps ymm8, ymm10, [r11 + r12 + 64]
    vfmadd231ps ymm8, ymm11, [r11 + r12 + 96]
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
.s1_ok:
    vfmadd231ps ymm0, ymm8, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    vfmadd231ps ymm0, ymm4, [rsi + rax]
    vfmadd231ps ymm1, ymm5, [rsi + rax + 32]
    vfmadd231ps ymm2, ymm6, [rsi + rax + 64]
    vfmadd231ps ymm3, ymm7, [rsi + rax + 96]
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    vbroadcastss ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    vfmadd231ps ymm1, ymm0, [rsi + rax]
    vfmadd231ps ymm2, ymm0, [rsi + rax + 32]
    vfmadd231ps ymm3, ymm0, [rsi + rax + 64]
    vfmadd231ps ymm4, ymm0, [rsi + rax + 96]
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
%endif

; ============================================================================
; v3 K-quant kernels (native Q4_K / Q6_K, weights stay packed in memory).
;
; Activation choice: FP32 (NOT FAST_Q8-style Q8_0). Rationale: Q4_K/Q6_K
; weights are unsigned 4/6-bit with an affine offset (Q4_K: d*sc*q-dmin*mn;
; Q6_K: d*sc*(q-32)). Pairing them with Q8_0-quantized activations would need
; TWO integer matmuls per sub-block (one for q, one for the correction term)
; plus unpack to int8 lanes. With FP32 activations the affine form folds into
; one FMA per lane: w = a*q - b, acc += w*x = a*(q*x) - b*x. This keeps the
; packed footprint (4.5/6.56 bpw) intact, needs no quantize pass, is exact on
; the embedding dequant path, and gives bit-stable results across thread
; counts. K must be a multiple of 256 (Qwen3-0.6B: 1024/2048/3072); the v3
; loader gate enforces it.
;
; Q4_K sub-block scale/min unpack (ggml get_scale_min_k4), j in 0..7, jm=j&3:
;   j<4 : sc = aux[jm]&63, mn = aux[jm+4]&63
;   j>=4: sc = (aux[jm+8]&15)|((aux[jm]>>6)<<4),
;         mn = (aux[jm+8]>>4)|((aux[jm]>>6)<<4)
; qs layout: for blk in 0..3, qs[blk*32 + l] holds elem blk*64+l (lo nibble)
; and elem blk*64+32+l (hi nibble); sub-block j = 2*blk (lo) / 2*blk+1 (hi).
; Q5_K/Q2_K/Q3_K (WS2): see kernels at file tail. 176B/84B/110B per 256 elems.
; Q6_K: ql[128] then qh[64] then int8 scales[16] then fp16 d (210B/block).
;   Per 128-elem half h (0/1): l in 0..31, is = l>>4:
;     q1 = (ql[h*64+l]&15)    | ((qh[h*32+l]    )&3)<<4)  -> elem base+l
;     q2 = (ql[h*64+32+l]&15) | ((qh[h*32+l]>>2 )&3)<<4)  -> elem base+32+l
;     q3 = (ql[h*64+l]>>4)    | ((qh[h*32+l]>>4 )&3)<<4)  -> elem base+64+l
;     q4 = (ql[h*64+32+l]>>4) | ((qh[h*32+l]>>6 )&3)<<4)  -> elem base+96+l
;     value = d * scales[h*8 + is + {0,2,4,6}] * (q-32)
; ============================================================================

section .text

; Scalar helper: Q4_K scale/min integers for sub-block j.
; Input : rbx = aux ptr, ecx = j (0..7)
; Output: r9d = sc, r10d = mn. Clobbers r11, eax.
q4k_sc_mn:
    mov     r11d, ecx
    and     r11d, 3                     ; jm
    cmp     ecx, 4
    jb      .lo
    ; ggml: d=(q[j+4]&15)|((q[j-4]>>6)<<4); m=(q[j+4]>>4)|((q[j]>>6)<<4)
    ; j=jm+4 => q[j+4]=aux[jm+8], q[j-4]=aux[jm], q[j]=aux[jm+4].
    movzx   r9d, byte [rbx + r11 + 8]   ; aux[jm+8]
    mov     r10d, r9d
    shr     r10d, 4                     ; mn low nibble = aux[jm+8]>>4
    and     r9d, 15                     ; sc low nibble = aux[jm+8]&15
    movzx   eax, byte [rbx + r11]       ; aux[jm] = q[j-4]
    shr     eax, 6
    shl     eax, 4                      ; (aux[jm]>>6)<<4
    or      r9d, eax                    ; sc complete
    movzx   eax, byte [rbx + r11 + 4]   ; aux[jm+4] = q[j]
    shr     eax, 6
    shl     eax, 4                      ; (aux[jm+4]>>6)<<4
    or      r10d, eax                   ; mn complete
    ret
.lo:
    movzx   r9d, byte [rbx + r11]       ; aux[jm]
    and     r9d, 63
    movzx   r10d, byte [rbx + r11 + 4]  ; aux[jm+4]
    and     r10d, 63
    ret


section .rodata
align 32
kq_mask15: times 8 dw 15
section .text

%macro KQ_STORE8 4      ; %1=ymm q, %2=ymm a, %3=ymm b, %4=+off (no brackets)
    vcvtdq2ps %1, %1
    vmulps    %1, %1, %2
    vsubps    %1, %1, %3
    vmovups   [r8 + %4], %1
%endmacro

; ----------------------------------------------------------------------------
; void dequant_row_q4k(const void *row_ptr, float *out, uint64 K)
; rdi = packed row (K/256 blocks of 144B), rsi = out, rdx = K (mult of 256)
; ----------------------------------------------------------------------------
dequant_row_q4k:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rdx
    shr     r13, 8                      ; nb
    mov     r12, rsi                    ; out base
    xor     r14d, r14d                  ; i = 0
.dq_blk:
    cmp     r14, r13
    jae     .dq_done
    mov     r15, r14
    imul    r15, 144
    add     r15, rdi                    ; blk
    lea     rbx, [r15 + 4]              ; aux
    movzx   eax, word [r15]
    vmovd   xmm14, eax
    vcvtph2ps xmm14, xmm14              ; d
    movzx   eax, word [r15 + 2]
    vmovd   xmm15, eax
    vcvtph2ps xmm15, xmm15              ; dmin
    xor     ecx, ecx                    ; j = 0
.dq_sub:
    cmp     ecx, 8
    jae     .dq_next_blk
    call    q4k_sc_mn
    vcvtsi2ss xmm0, xmm0, r9d
    vmulss  xmm0, xmm0, xmm14
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm15
    vbroadcastss ymm12, xmm0            ; a
    vbroadcastss ymm13, xmm1            ; b
    mov     r11d, ecx
    shr     r11d, 1                     ; blk = j>>1
    shl     r11, 5                      ; blk*32
    lea     rax, [r15 + r11 + 16]       ; packed segment (32B)
    test    ecx, 1
    jnz     .dq_hi
    ; ---- lo nibbles ----
    vpmovzxbw xmm2, qword [rax]         ; bytes 0..7  -> words
    vpmovzxbw xmm3, qword [rax + 8]     ; bytes 8..15
    vpmovzxbw xmm4, qword [rax + 16]    ; bytes 16..23
    vpmovzxbw xmm5, qword [rax + 24]    ; bytes 24..31
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2                ; elems 0..7
    vpmovzxwd ymm3, xmm3                ; elems 8..15
    vpmovzxwd ymm4, xmm4                ; elems 16..23
    vpmovzxwd ymm5, xmm5                ; elems 24..31
    mov     r8, rcx
    sub     r8, r8                        ; (blk*64)*4 via ecx: off = (j&~1)*128
    mov     r8d, ecx
    and     r8d, -2
    shl     r8, 7                       ; j0*128 bytes
    lea     r8, [r12 + r8]
    KQ_STORE8 ymm2, ymm12, ymm13, 0
    KQ_STORE8 ymm3, ymm12, ymm13, 32
    KQ_STORE8 ymm4, ymm12, ymm13, 64
    KQ_STORE8 ymm5, ymm12, ymm13, 96
    jmp     .dq_adv
.dq_hi:
    vpmovzxbw xmm2, qword [rax]
    vpmovzxbw xmm3, qword [rax + 8]
    vpmovzxbw xmm4, qword [rax + 16]
    vpmovzxbw xmm5, qword [rax + 24]
    vpsrlw  xmm2, xmm2, 4
    vpsrlw  xmm3, xmm3, 4
    vpsrlw  xmm4, xmm4, 4
    vpsrlw  xmm5, xmm5, 4
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2
    vpmovzxwd ymm3, xmm3
    vpmovzxwd ymm4, xmm4
    vpmovzxwd ymm5, xmm5
    mov     r8d, ecx
    and     r8d, -2
    shl     r8, 7
    lea     r8, [r12 + r8]
    KQ_STORE8 ymm2, ymm12, ymm13, 128
    KQ_STORE8 ymm3, ymm12, ymm13, 160
    KQ_STORE8 ymm4, ymm12, ymm13, 192
    KQ_STORE8 ymm5, ymm12, ymm13, 224
.dq_adv:
    inc     ecx
    jmp     .dq_sub
.dq_next_blk:
    add     r12, 1024                   ; 256 floats
    inc     r14
    jmp     .dq_blk
.dq_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q4k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; FP32 activations; K multiple of 256; row = (K/256)*144 packed bytes.
; Per sub-block: acc += a*(q*x) - b*x  (a=d*sc, b=dmin*mn) via
; vfmadd231ps (a*q*x) then vfnmadd231ps (-b*x). Block ptr in r15, aux in rbx.
; ----------------------------------------------------------------------------
matmul_q4k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rcx
    shr     r13, 8                      ; nb = K/256
    mov     r14, r9
    sub     r14, r8                     ; rows_left
    jle     .mq4_done
    mov     r12, rsi                    ; x base
    mov     r15, r8
    imul    r15, r13
    imul    r15, 144
    add     r15, rdi                    ; r15 = w_cur row start (rax is scratch!)
    lea     rdx, [rdx + r8*4]           ; out_cur
    mov     rbp, r15                    ; row start base (survives)
.mq4_row:
    mov     r15, rbp
    vxorps  ymm14, ymm14, ymm14
    vxorps  ymm15, ymm15, ymm15
    vxorps  ymm12, ymm12, ymm12
    vxorps  ymm13, ymm13, ymm13
    ; r15 = blk ptr (row start; rax/eax are inner-loop scratch)
    xor     r8d, r8d                    ; blk idx = 0 (r0 consumed at entry)
.mq4_blk:
    cmp     r8, r13
    jae     .mq4_red
    lea     rbx, [r15 + 4]              ; aux
    movzx   eax, word [r15]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8                ; d
    movzx   eax, word [r15 + 2]
    vmovd   xmm9, eax
    vcvtph2ps xmm9, xmm9                ; dmin
    xor     ecx, ecx                    ; j = 0
.mq4_sub:
    cmp     ecx, 8
    jae     .mq4_next_blk
    call    q4k_sc_mn                   ; r9d=sc r10d=mn (rbx=aux)
    vcvtsi2ss xmm0, xmm0, r9d
    vmulss  xmm0, xmm0, xmm8            ; a = d*sc
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm9            ; b = dmin*mn
    vbroadcastss ymm0, xmm0
    vbroadcastss ymm1, xmm1
    mov     r11d, ecx
    shr     r11d, 1                     ; blk64 = j>>1
    shl     r11, 5                      ; *32 packed offset
    lea     r10, [r15 + r11 + 16]       ; packed segment
    mov     r11, r8
    shl     r11, 10                     ; blk*1024 x-bytes
    mov     eax, ecx
    and     eax, -2
    shl     eax, 7                      ; (j&~1)*128 x-bytes
    add     r11, rax
    lea     r11, [r12 + r11]            ; x group ptr (lo); hi adds 128
    test    ecx, 1
    jnz     .mq4_hi
    vpmovzxbw xmm2, qword [r10]
    vpmovzxbw xmm3, qword [r10 + 8]
    vpmovzxbw xmm4, qword [r10 + 16]
    vpmovzxbw xmm5, qword [r10 + 24]
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2
    vpmovzxwd ymm3, xmm3
    vpmovzxwd ymm4, xmm4
    vpmovzxwd ymm5, xmm5
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps    ymm2, ymm2, ymm0
    vmulps    ymm3, ymm3, ymm0
    vmulps    ymm4, ymm4, ymm0
    vmulps    ymm5, ymm5, ymm0
    vsubps    ymm2, ymm2, ymm1
    vsubps    ymm3, ymm3, ymm1
    vsubps    ymm4, ymm4, ymm1
    vsubps    ymm5, ymm5, ymm1
    vfmadd231ps ymm14, ymm2, [r11]
    vfmadd231ps ymm15, ymm3, [r11 + 32]
    vfmadd231ps ymm12, ymm4, [r11 + 64]
    vfmadd231ps ymm13, ymm5, [r11 + 96]
    jmp     .mq4_adv
.mq4_hi:
    add     r11, 128                    ; hi group x offset (+32 elems)
    vpmovzxbw xmm2, qword [r10]
    vpmovzxbw xmm3, qword [r10 + 8]
    vpmovzxbw xmm4, qword [r10 + 16]
    vpmovzxbw xmm5, qword [r10 + 24]
    vpsrlw  xmm2, xmm2, 4
    vpsrlw  xmm3, xmm3, 4
    vpsrlw  xmm4, xmm4, 4
    vpsrlw  xmm5, xmm5, 4
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2
    vpmovzxwd ymm3, xmm3
    vpmovzxwd ymm4, xmm4
    vpmovzxwd ymm5, xmm5
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps    ymm2, ymm2, ymm0
    vmulps    ymm3, ymm3, ymm0
    vmulps    ymm4, ymm4, ymm0
    vmulps    ymm5, ymm5, ymm0
    vsubps    ymm2, ymm2, ymm1
    vsubps    ymm3, ymm3, ymm1
    vsubps    ymm4, ymm4, ymm1
    vsubps    ymm5, ymm5, ymm1
    vfmadd231ps ymm14, ymm2, [r11]
    vfmadd231ps ymm15, ymm3, [r11 + 32]
    vfmadd231ps ymm12, ymm4, [r11 + 64]
    vfmadd231ps ymm13, ymm5, [r11 + 96]
.mq4_adv:
    inc     ecx
    jmp     .mq4_sub
.mq4_next_blk:
    add     r15, 144
    inc     r8
    jmp     .mq4_blk
.mq4_red:
    vaddps  ymm14, ymm14, ymm15
    vaddps  ymm12, ymm12, ymm13
    vaddps  ymm14, ymm14, ymm12
    vhaddps ymm14, ymm14, ymm14
    vhaddps ymm14, ymm14, ymm14
    vextractf128 xmm15, ymm14, 1
    vaddss  xmm14, xmm14, xmm15
    vmovss  [rdx], xmm14
    add     rdx, 4
    mov     r11, r13
    imul    r11, 144
    add     rbp, r11                    ; next row start
    dec     r14
    jnz     .mq4_row
.mq4_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Macro: emit one Q6_K scalar element.
; %1 = ql byte source expr (e.g. [rbx+rdx]), %2 = >> shift for qh (0/2/4/6),
; %3 = scale offset (0/2/4/6 added to is), %4 = out byte offset from r8 base
;      for l (e.g. rdx*4, rdx*4+128 ...)
; Regs: r10d = qh[l] (preserved), eax = is, xmm14 = d (scalar).
; Clobbers: esi, edi, xmm0, xmm1. Preserves rbx, rdx, r8, r9, r11, r12, r15.
%macro Q6K_ELEM 4
    movzx   esi, byte %1
    %if %2 == 0
    and     esi, 15
    %elif %2 == 4
    shr     esi, 4
    %else
    ; q2/q4 use ql+32: caller passes the +32 byte expr and %2 in {2,6}
    ; handled by generic path below
    %endif
    mov     edi, r10d
    shr     edi, %2
    and     edi, 3
    shl     edi, 4
    %if %2 == 2
    and     esi, 15
    %elif %2 == 6
    shr     esi, 4
    %endif
    or      esi, edi
    sub     esi, 32                     ; q-32
    movsx   edi, byte [r11 + rax + %3]
    vcvtsi2ss xmm0, xmm0, esi
    vcvtsi2ss xmm1, xmm1, edi
    vmulss  xmm1, xmm1, xmm14
    vmulss  xmm0, xmm0, xmm1
    vmovss  [r8 + %4], xmm0
%endmacro

; ----------------------------------------------------------------------------
; void dequant_row_q6k(const void *row_ptr, float *out, uint64 K)
; rdi = packed row (K/256 blocks of 210B), rsi = out, rdx = K (mult of 256)
; ----------------------------------------------------------------------------
dequant_row_q6k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbp, rdi                    ; row base (edi clobbered by Q6K_ELEM!)
    mov     r13, rdx
    shr     r13, 8                      ; nb
    mov     r12, rsi                    ; out blk base
    xor     r14d, r14d                  ; i = 0
.dk_blk:
    cmp     r14, r13
    jae     .dk_done
    mov     r15, r14
    imul    r15, 210
    add     r15, rbp                    ; blk
    movzx   eax, word [r15 + 208]
    vmovd   xmm14, eax
    vcvtph2ps xmm14, xmm14              ; d
    xor     ecx, ecx                    ; h = 0
.dk_half:
    cmp     ecx, 2
    jae     .dk_next_blk
    mov     edx, ecx
    shl     edx, 6
    lea     rbx, [r15 + rdx]            ; ql half
    mov     edx, ecx
    shl     edx, 5
    lea     r9, [r15 + rdx + 128]       ; qh half
    mov     edx, ecx
    shl     edx, 3
    lea     r11, [r15 + rdx + 192]      ; scales half
    mov     r8d, ecx
    shl     r8d, 9
    add     r8, r12                     ; out half base
    xor     edx, edx                    ; l = 0
.dk_l:
    cmp     edx, 32
    jae     .dk_next_half
    mov     eax, edx
    shr     eax, 4                      ; is
    movzx   r10d, byte [r9 + rdx]       ; qh[l]
    Q6K_ELEM [rbx + rdx], 0, 0, rdx*4
    Q6K_ELEM [rbx + rdx + 32], 2, 2, rdx*4 + 128
    Q6K_ELEM [rbx + rdx], 4, 4, rdx*4 + 256
    Q6K_ELEM [rbx + rdx + 32], 6, 6, rdx*4 + 384
    inc     edx
    jmp     .dk_l
.dk_next_half:
    inc     ecx
    jmp     .dk_half
.dk_next_blk:
    add     r12, 1024
    inc     r14
    jmp     .dk_blk
.dk_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q6k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; FP32 activations; K multiple of 256; row = (K/256)*210 packed bytes.
; Scalar unpack + scalar FMA (correctness first; embed/lm-head dominated).
; Regs: r15=blk, rbx=ql half, r9=qh half, r11=scales half, r12=x base,
;       r13=nb, r14=rows_left; xmm14=acc, xmm15=d.
; NOTE: vfmadd231ss with mem operand needs the x value in a register:
; vfmadd231ss dst, src1, src2, mem is a 4-operand AVX-512 form -- NOT
; available in AVX2. Use explicit loads below: xmm0=q-32, xmm1=d*sc,
; xmm2=x[..]; acc += xmm0*xmm1*xmm2 via two FMAs? (q-32)*x first:
; acc = fma((q-32), x, acc) scaled -- do: t = (q-32)*x; acc += t*(d*sc).
; ----------------------------------------------------------------------------
matmul_q6k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rcx
    shr     r13, 8                      ; nb = K/256
    mov     r14, r9
    sub     r14, r8                     ; rows_left
    jle     .mk6_done
    mov     r12, rsi                    ; x base
    mov     r15, r8
    imul    r15, r13
    imul    r15, 210
    add     r15, rdi                    ; r15 = w_cur row start (rax is scratch)
    lea     rbp, [rdx + r8*4]           ; out_cur (survives loop)
.mk6_row:
    vxorps  xmm14, xmm14, xmm14         ; acc
    ; r15 = blk ptr (row start; advanced by .mk6_next_blk)
    xor     r8d, r8d                    ; blk idx = 0 (r0 consumed at entry)
.mk6_blk:
    cmp     r8, r13
    jae     .mk6_store
    movzx   eax, word [r15 + 208]
    vmovd   xmm15, eax
    vcvtph2ps xmm15, xmm15              ; d
    xor     ecx, ecx                    ; h = 0
.mk6_half:
    cmp     ecx, 2
    jae     .mk6_next_blk
    mov     edx, ecx
    shl     edx, 6
    lea     rbx, [r15 + rdx]            ; ql half
    mov     edx, ecx
    shl     edx, 5
    lea     r9, [r15 + rdx + 128]       ; qh half
    mov     edx, ecx
    shl     edx, 3
    lea     r11, [r15 + rdx + 192]      ; scales half
    xor     edx, edx                    ; l = 0
.mk6_l:
    cmp     edx, 32
    jae     .mk6_next_half
    mov     eax, edx
    shr     eax, 4                      ; is (eax; clobbered below, recomputed)
    movzx   esi, byte [r9 + rdx]        ; qh[l] (preserved in esi)
    ; x half base for (blk,h): r10 = r12 + blk*1024 + h*512.
    ; NOTE: r10d (low half) is the scale scratch ONLY within each q-step
    ; AFTER the x load address has been materialized into xmm0 via vmulss
    ; mem operand -- so compute address into r10 first, convert q (edi),
    ; then scale into r10d would destroy the pointer. Therefore: load
    ; x value FIRST into xmm2, then use r10d freely for scale.
    mov     r10, r8
    shl     r10, 10
    mov     eax, ecx
    shl     eax, 9
    add     r10, rax
    lea     r10, [r12 + r10]            ; x half base
    ; Preload the 4 x values (r10d will be clobbered as scale scratch below).
    vmovss  xmm2, [r10 + rdx*4]
    vmovss  xmm3, [r10 + rdx*4 + 128]
    vmovss  xmm4, [r10 + rdx*4 + 256]
    vmovss  xmm5, [r10 + rdx*4 + 384]
    ; --- q1 (x + l*4, scale is+0) ---
    movzx   edi, byte [rbx + rdx]
    and     edi, 15
    mov     r10d, esi
    and     r10d, 3
    shl     r10d, 4
    or      edi, r10d
    sub     edi, 32
    mov     eax, edx
    shr     eax, 4
    movsx   r10d, byte [r11 + rax]
    vcvtsi2ss xmm0, xmm0, edi
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm15
    vmulss  xmm0, xmm0, xmm2
    vfmadd231ss xmm14, xmm0, xmm1
    ; --- q2 (x + 128 + l*4, scale is+2) ---
    movzx   edi, byte [rbx + rdx + 32]
    and     edi, 15
    mov     r10d, esi
    shr     r10d, 2
    and     r10d, 3
    shl     r10d, 4
    or      edi, r10d
    sub     edi, 32
    mov     eax, edx
    shr     eax, 4
    movsx   r10d, byte [r11 + rax + 2]
    vcvtsi2ss xmm0, xmm0, edi
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm15
    vmulss  xmm0, xmm0, xmm3
    vfmadd231ss xmm14, xmm0, xmm1
    ; --- q3 (x + 256 + l*4, scale is+4) ---
    movzx   edi, byte [rbx + rdx]
    shr     edi, 4
    mov     r10d, esi
    shr     r10d, 4
    and     r10d, 3
    shl     r10d, 4
    or      edi, r10d
    sub     edi, 32
    mov     eax, edx
    shr     eax, 4
    movsx   r10d, byte [r11 + rax + 4]
    vcvtsi2ss xmm0, xmm0, edi
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm15
    vmulss  xmm0, xmm0, xmm4
    vfmadd231ss xmm14, xmm0, xmm1
    ; --- q4 (x + 384 + l*4, scale is+6) ---
    movzx   edi, byte [rbx + rdx + 32]
    shr     edi, 4
    mov     r10d, esi
    shr     r10d, 6
    and     r10d, 3
    shl     r10d, 4
    or      edi, r10d
    sub     edi, 32
    mov     eax, edx
    shr     eax, 4
    movsx   r10d, byte [r11 + rax + 6]
    vcvtsi2ss xmm0, xmm0, edi
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm15
    vmulss  xmm0, xmm0, xmm5
    vfmadd231ss xmm14, xmm0, xmm1
    inc     edx
    jmp     .mk6_l
.mk6_next_half:
    inc     ecx
    jmp .mk6_half
.mk6_next_blk:
    add     r15, 210
    inc     r8
    jmp .mk6_blk
.mk6_store:
    vmovss  [rbp], xmm14
    add     rbp, 4
    ; r15 already at next row start
    dec     r14
    jnz     .mk6_row
.mk6_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; v3 WS2 kernels: Q5_K (176B), Q2_K (84B), Q3_K (110B) — FP32 activations,
; same accumulate pattern as matmul_q4k_range. K multiple of 256.
; Q5_K streaming AVX2 (like Q4_K); Q2_K/Q3_K scalar unpack (like Q6_K).
; ============================================================================

; ---- shared rodata for Q3_K scale shuffle (ggml masks) ----
section .rodata
align 32
kq3_kmask1: dd 0x03030303
kq3_kmask2: dd 0x0f0f0f0f
section .text

; ----------------------------------------------------------------------------
; void dequant_row_q5k(const void *row_ptr, float *out, uint64 K)
; rdi = packed row (K/256 blocks of 176B), rsi = out, rdx = K (mult of 256)
; regs: r12 out_blk, r13 nb, r14 blk, r15 blkptr, rbx aux, esi=qh bitmask,
;       edi=qh byte index, rax/yymm scratch
; ----------------------------------------------------------------------------
dequant_row_q5k:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rdx
    shr     r13, 8                      ; nb
    mov     r12, rsi                    ; out base
    xor     r14d, r14d                  ; i = 0
.d5_blk:
    cmp     r14, r13
    jae     .d5_done
    mov     r15, r14
    imul    r15, 176
    add     r15, rdi                    ; blk
    lea     rbx, [r15 + 4]              ; aux
    movzx   eax, word [r15]
    vmovd   xmm14, eax
    vcvtph2ps xmm14, xmm14              ; d
    movzx   eax, word [r15 + 2]
    vmovd   xmm15, eax
    vcvtph2ps xmm15, xmm15              ; dmin
    xor     ecx, ecx                    ; j = 0
.d5_sub:
    cmp     ecx, 8
    jae     .d5_next_blk
    call    q4k_sc_mn
    vcvtsi2ss xmm0, xmm0, r9d
    vmulss  xmm0, xmm0, xmm14
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm15
    vbroadcastss ymm12, xmm0            ; a
    vbroadcastss ymm13, xmm1            ; b
    mov     r11d, ecx
    shr     r11d, 1                     ; blk64 = j>>1
    shl     r11, 5                      ; *32 packed offset
    lea     rax, [r15 + r11 + 48]       ; qs segment (32B)
    mov     r8d, ecx
    and     r8d, -2
    shl     r8, 7                       ; (j&~1)*128 out-bytes
    lea     r8, [r12 + r8]
    mov     esi, 1
    shl     esi, cl                      ; esi = 1<<j (qh bitmask)
    mov     r10d, ecx
    shr     r10d, 3                     ; r10d = j>>3 (qh byte index, 0 for j<8); rdi=row ptr LIVE
    test    ecx, 1
    jnz     .d5_hi
    ; ---- lo nibble + 16*(qh[l]&esi) ----
    vpmovzxbw xmm2, qword [rax]
    vpmovzxbw xmm3, qword [rax + 8]
    vpmovzxbw xmm4, qword [rax + 16]
    vpmovzxbw xmm5, qword [rax + 24]
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2                ; elems 0..7
    vpmovzxwd ymm3, xmm3                ; elems 8..15
    vpmovzxwd ymm4, xmm4                ; elems 16..23
    vpmovzxwd ymm5, xmm5                ; elems 24..31
    vpmovzxbw xmm6, qword [r15 + r10 + 16]   ; qh[l] 0..7
    vpmovzxbw xmm7, qword [r15 + r10 + 24]   ; qh[l] 8..15
    vpmovzxbw xmm8, qword [r15 + r10 + 32]   ; qh[l] 16..23
    vpmovzxbw xmm9, qword [r15 + r10 + 40]   ; qh[l] 24..31
    vmovd   xmm0, esi
    vpbroadcastw xmm0, xmm0            ; word mask = 1<<j (esi)
    vpand   xmm6, xmm6, xmm0
    vpand   xmm7, xmm7, xmm0
    vpand   xmm8, xmm8, xmm0
    vpand   xmm9, xmm9, xmm0
    vpmovzxwd ymm6, xmm6
    vpmovzxwd ymm7, xmm7
    vpmovzxwd ymm8, xmm8
    vpmovzxwd ymm9, xmm9
    vmovd   xmm0, ecx
    vpbroadcastd ymm0, xmm0 ; count vector = j (dwords)
    vpsrlvd ymm6, ymm6, ymm0   ; (1<<j)>>j = 1
    vpsrlvd ymm7, ymm7, ymm0
    vpsrlvd ymm8, ymm8, ymm0
    vpsrlvd ymm9, ymm9, ymm0
    vpslld  ymm6, ymm6, 4              ; -> 16
    vpslld  ymm7, ymm7, 4
    vpslld  ymm8, ymm8, 4
    vpslld  ymm9, ymm9, 4
    vpaddd  ymm2, ymm2, ymm6
    vpaddd  ymm3, ymm3, ymm7
    vpaddd  ymm4, ymm4, ymm8
    vpaddd  ymm5, ymm5, ymm9
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps    ymm2, ymm2, ymm12
    vmulps    ymm3, ymm3, ymm12
    vmulps    ymm4, ymm4, ymm12
    vmulps    ymm5, ymm5, ymm12
    vsubps    ymm2, ymm2, ymm13
    vsubps    ymm3, ymm3, ymm13
    vsubps    ymm4, ymm4, ymm13
    vsubps    ymm5, ymm5, ymm13
    vmovups   [r8], ymm2
    vmovups   [r8 + 32], ymm3
    vmovups   [r8 + 64], ymm4
    vmovups   [r8 + 96], ymm5
    jmp     .d5_adv
.d5_hi:
    add     r8, 128                     ; hi group (+32 elems)
    vpmovzxbw xmm2, qword [rax]
    vpmovzxbw xmm3, qword [rax + 8]
    vpmovzxbw xmm4, qword [rax + 16]
    vpmovzxbw xmm5, qword [rax + 24]
    vpsrlw  xmm2, xmm2, 4
    vpsrlw  xmm3, xmm3, 4
    vpsrlw  xmm4, xmm4, 4
    vpsrlw  xmm5, xmm5, 4
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2
    vpmovzxwd ymm3, xmm3
    vpmovzxwd ymm4, xmm4
    vpmovzxwd ymm5, xmm5
    vpmovzxbw xmm6, qword [r15 + r10 + 16]
    vpmovzxbw xmm7, qword [r15 + r10 + 24]
    vpmovzxbw xmm8, qword [r15 + r10 + 32]
    vpmovzxbw xmm9, qword [r15 + r10 + 40]
    vmovd   xmm0, esi
    vpbroadcastw xmm0, xmm0            ; word mask = 1<<j (esi)
    vpand   xmm6, xmm6, xmm0
    vpand   xmm7, xmm7, xmm0
    vpand   xmm8, xmm8, xmm0
    vpand   xmm9, xmm9, xmm0
    vpmovzxwd ymm6, xmm6
    vpmovzxwd ymm7, xmm7
    vpmovzxwd ymm8, xmm8
    vpmovzxwd ymm9, xmm9
    vmovd   xmm0, ecx
    vpbroadcastd ymm0, xmm0 ; count vector = j (dwords)
    vpsrlvd ymm6, ymm6, ymm0   ; (1<<j)>>j = 1
    vpsrlvd ymm7, ymm7, ymm0
    vpsrlvd ymm8, ymm8, ymm0
    vpsrlvd ymm9, ymm9, ymm0
    vpslld  ymm6, ymm6, 4              ; -> 16
    vpslld  ymm7, ymm7, 4
    vpslld  ymm8, ymm8, 4
    vpslld  ymm9, ymm9, 4
    vpaddd  ymm2, ymm2, ymm6
    vpaddd  ymm3, ymm3, ymm7
    vpaddd  ymm4, ymm4, ymm8
    vpaddd  ymm5, ymm5, ymm9
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps    ymm2, ymm2, ymm12
    vmulps    ymm3, ymm3, ymm12
    vmulps    ymm4, ymm4, ymm12
    vmulps    ymm5, ymm5, ymm12
    vsubps    ymm2, ymm2, ymm13
    vsubps    ymm3, ymm3, ymm13
    vsubps    ymm4, ymm4, ymm13
    vsubps    ymm5, ymm5, ymm13
    vmovups   [r8], ymm2
    vmovups   [r8 + 32], ymm3
    vmovups   [r8 + 64], ymm4
    vmovups   [r8 + 96], ymm5
.d5_adv:
    inc     ecx
    jmp     .d5_sub
.d5_next_blk:
    add     r12, 1024
    inc     r14
    jmp     .d5_blk
.d5_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q5k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; FP32 activations; K multiple of 256; row = (K/256)*176 packed bytes.
; Same vector body as dequant_row_q5k fused into ymm14/ymm15/ymm12/ymm13.
; regs: r12 xbase, r13 nb, r14 rows_left, r15 blk, rbp rowbase, rbx aux,
;       esi=qh bitmask, edi=qh byte index (=j>>3=0 for j<8)
; ----------------------------------------------------------------------------
matmul_q5k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rcx
    shr     r13, 8                      ; nb = K/256
    mov     r14, r9
    sub     r14, r8                     ; rows_left
    jle     .m5_done
    mov     r12, rsi                    ; x base
    mov     r15, r8
    imul    r15, r13
    imul    r15, 176
    add     r15, rdi                    ; r15 = w_cur row start (rax is scratch!)
    lea     rbp, [rdx + r8*4]           ; out_cur
    ; r15 self-advances by 176/block; after the block loop it is the next row
    ; start (same pattern as matmul_q6k_range), so no separate row-base register.
.m5_row:
    vxorps  ymm14, ymm14, ymm14
    vxorps  ymm15, ymm15, ymm15
    vxorps  ymm12, ymm12, ymm12
    vxorps  ymm13, ymm13, ymm13
    xor     r8d, r8d                    ; blk idx = 0 (r0 consumed at entry)
.m5_blk:
    cmp     r8, r13
    jae     .m5_red
    lea     rbx, [r15 + 4]              ; aux
    movzx   eax, word [r15]
    vmovd   xmm8, eax
    vcvtph2ps xmm8, xmm8                ; d
    movzx   eax, word [r15 + 2]
    vmovd   xmm9, eax
    vcvtph2ps xmm9, xmm9                ; dmin
    xor     ecx, ecx                    ; j = 0
.m5_sub:
    cmp     ecx, 8
    jae     .m5_next_blk
    call    q4k_sc_mn                   ; r9d=sc r10d=mn (rbx=aux)
    vcvtsi2ss xmm0, xmm0, r9d
    vmulss  xmm0, xmm0, xmm8            ; a = d*sc
    vcvtsi2ss xmm1, xmm1, r10d
    vmulss  xmm1, xmm1, xmm9            ; b = dmin*mn
    vbroadcastss ymm0, xmm0
    vbroadcastss ymm1, xmm1
    mov     r11d, ecx
    shr     r11d, 1                     ; blk64 = j>>1
    shl     r11, 5                      ; *32 packed offset
    lea     r10, [r15 + r11 + 48]       ; packed segment
    mov     r11, r8
    shl     r11, 10                     ; blk*1024 x-bytes
    mov     eax, ecx
    and     eax, -2
    shl     eax, 7                      ; (j&~1)*128 x-bytes
    add     r11, rax
    lea     r11, [r12 + r11]            ; x group ptr (lo); hi adds 128
    mov     esi, 1
    shl     esi, cl                      ; esi = 1<<j (qh bitmask)
    mov     edi, ecx
    shr     edi, 3                      ; edi = j>>3 (qh byte index, 0 for j<8)
    test    ecx, 1
    jnz     .m5_hi
    vpmovzxbw xmm2, qword [r10]
    vpmovzxbw xmm3, qword [r10 + 8]
    vpmovzxbw xmm4, qword [r10 + 16]
    vpmovzxbw xmm5, qword [r10 + 24]
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2
    vpmovzxwd ymm3, xmm3
    vpmovzxwd ymm4, xmm4
    vpmovzxwd ymm5, xmm5
    ; qh contribution in two halves: xmm8/xmm9 hold d/dmin across sub-blocks!
    vpmovzxbw xmm6, qword [r15 + rdi + 16]
    vpmovzxbw xmm7, qword [r15 + rdi + 24]
    vmovd   xmm10, esi
    vpbroadcastw xmm10, xmm10          ; word mask = 1<<j (ymm0 holds a!)
    vpand   xmm6, xmm6, xmm10
    vpand   xmm7, xmm7, xmm10
    vpmovzxwd ymm6, xmm6
    vpmovzxwd ymm7, xmm7
    vmovd   xmm10, ecx
    vpbroadcastd ymm10, xmm10          ; count vector = j (dwords)
    vpsrlvd ymm6, ymm6, ymm10          ; (1<<j)>>j = 1
    vpsrlvd ymm7, ymm7, ymm10
    vpslld  ymm6, ymm6, 4              ; -> 16
    vpslld  ymm7, ymm7, 4
    vpaddd  ymm2, ymm2, ymm6
    vpaddd  ymm3, ymm3, ymm7
    vpmovzxbw xmm6, qword [r15 + rdi + 32]
    vpmovzxbw xmm7, qword [r15 + rdi + 40]
    vmovd   xmm10, esi
    vpbroadcastw xmm10, xmm10          ; word mask = 1<<j
    vpand   xmm6, xmm6, xmm10
    vpand   xmm7, xmm7, xmm10
    vpmovzxwd ymm6, xmm6
    vpmovzxwd ymm7, xmm7
    vmovd   xmm10, ecx
    vpbroadcastd ymm10, xmm10          ; count vector = j (dwords)
    vpsrlvd ymm6, ymm6, ymm10
    vpsrlvd ymm7, ymm7, ymm10
    vpslld  ymm6, ymm6, 4              ; -> 16
    vpslld  ymm7, ymm7, 4
    vpaddd  ymm4, ymm4, ymm6
    vpaddd  ymm5, ymm5, ymm7
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps    ymm2, ymm2, ymm0
    vmulps    ymm3, ymm3, ymm0
    vmulps    ymm4, ymm4, ymm0
    vmulps    ymm5, ymm5, ymm0
    vsubps    ymm2, ymm2, ymm1
    vsubps    ymm3, ymm3, ymm1
    vsubps    ymm4, ymm4, ymm1
    vsubps    ymm5, ymm5, ymm1
    vfmadd231ps ymm14, ymm2, [r11]
    vfmadd231ps ymm15, ymm3, [r11 + 32]
    vfmadd231ps ymm12, ymm4, [r11 + 64]
    vfmadd231ps ymm13, ymm5, [r11 + 96]
    jmp     .m5_adv
.m5_hi:
    add     r11, 128                    ; hi group x offset (+32 elems)
    vpmovzxbw xmm2, qword [r10]
    vpmovzxbw xmm3, qword [r10 + 8]
    vpmovzxbw xmm4, qword [r10 + 16]
    vpmovzxbw xmm5, qword [r10 + 24]
    vpsrlw  xmm2, xmm2, 4
    vpsrlw  xmm3, xmm3, 4
    vpsrlw  xmm4, xmm4, 4
    vpsrlw  xmm5, xmm5, 4
    vpand   xmm2, xmm2, [rel kq_mask15]
    vpand   xmm3, xmm3, [rel kq_mask15]
    vpand   xmm4, xmm4, [rel kq_mask15]
    vpand   xmm5, xmm5, [rel kq_mask15]
    vpmovzxwd ymm2, xmm2
    vpmovzxwd ymm3, xmm3
    vpmovzxwd ymm4, xmm4
    vpmovzxwd ymm5, xmm5
    ; qh contribution in two halves: xmm8/xmm9 hold d/dmin across sub-blocks!
    vpmovzxbw xmm6, qword [r15 + rdi + 16]
    vpmovzxbw xmm7, qword [r15 + rdi + 24]
    vmovd   xmm10, esi
    vpbroadcastw xmm10, xmm10          ; word mask = 1<<j (ymm0 holds a!)
    vpand   xmm6, xmm6, xmm10
    vpand   xmm7, xmm7, xmm10
    vpmovzxwd ymm6, xmm6
    vpmovzxwd ymm7, xmm7
    vmovd   xmm10, ecx
    vpbroadcastd ymm10, xmm10          ; count vector = j (dwords)
    vpsrlvd ymm6, ymm6, ymm10          ; (1<<j)>>j = 1
    vpsrlvd ymm7, ymm7, ymm10
    vpslld  ymm6, ymm6, 4              ; -> 16
    vpslld  ymm7, ymm7, 4
    vpaddd  ymm2, ymm2, ymm6
    vpaddd  ymm3, ymm3, ymm7
    vpmovzxbw xmm6, qword [r15 + rdi + 32]
    vpmovzxbw xmm7, qword [r15 + rdi + 40]
    vmovd   xmm10, esi
    vpbroadcastw xmm10, xmm10          ; word mask = 1<<j
    vpand   xmm6, xmm6, xmm10
    vpand   xmm7, xmm7, xmm10
    vpmovzxwd ymm6, xmm6
    vpmovzxwd ymm7, xmm7
    vmovd   xmm10, ecx
    vpbroadcastd ymm10, xmm10          ; count vector = j (dwords)
    vpsrlvd ymm6, ymm6, ymm10
    vpsrlvd ymm7, ymm7, ymm10
    vpslld  ymm6, ymm6, 4              ; -> 16
    vpslld  ymm7, ymm7, 4
    vpaddd  ymm4, ymm4, ymm6
    vpaddd  ymm5, ymm5, ymm7
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps    ymm2, ymm2, ymm0
    vmulps    ymm3, ymm3, ymm0
    vmulps    ymm4, ymm4, ymm0
    vmulps    ymm5, ymm5, ymm0
    vsubps    ymm2, ymm2, ymm1
    vsubps    ymm3, ymm3, ymm1
    vsubps    ymm4, ymm4, ymm1
    vsubps    ymm5, ymm5, ymm1
    vfmadd231ps ymm14, ymm2, [r11]
    vfmadd231ps ymm15, ymm3, [r11 + 32]
    vfmadd231ps ymm12, ymm4, [r11 + 64]
    vfmadd231ps ymm13, ymm5, [r11 + 96]
.m5_adv:
    inc     ecx
    jmp     .m5_sub
.m5_next_blk:
    add     r15, 176
    inc     r8
    jmp     .m5_blk
.m5_red:
    vaddps  ymm14, ymm14, ymm15
    vaddps  ymm12, ymm12, ymm13
    vaddps  ymm14, ymm14, ymm12
    vhaddps ymm14, ymm14, ymm14
    vhaddps ymm14, ymm14, ymm14
    vextractf128 xmm15, ymm14, 1
    vaddss  xmm14, xmm14, xmm15
    vmovss  [rbp], xmm14
    add     rbp, 4
    dec     r14
    jnz     .m5_row
.m5_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q2k(const void *row_ptr, float *out, uint64 K)
; rdi = packed row (K/256 blocks of 84B), rsi = out, rdx = K (mult of 256)
; block: scales[16] | qs[64] | d fp16 | dmin fp16.
; regs: r12 outblk, r13 nb, r14 blk, r15 blkptr, rbp j, r8d is_, r9d n,
;       r10d shift, r11 qseg, rsi outsub, edx l; xmm14=d, xmm15=dmin
; ----------------------------------------------------------------------------
dequant_row_q2k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rdx
    shr     r13, 8                      ; nb
    mov     r12, rsi                    ; out base
    xor     r14d, r14d                  ; i = 0
.d2_blk:
    cmp     r14, r13
    jae     .d2_done
    mov     r15, r14
    imul    r15, 84
    add     r15, rdi                    ; blk
    movzx   eax, word [r15 + 80]
    vmovd   xmm14, eax
    vcvtph2ps xmm14, xmm14              ; d
    movzx   eax, word [r15 + 82]
    vmovd   xmm15, eax
    vcvtph2ps xmm15, xmm15              ; dmin
    xor     r8d, r8d                    ; is_ = 0
    xor     r9d, r9d                    ; n = 0
.d2_half:
    cmp     r9, 2
    jae     .d2_next_blk
    mov     eax, r9d
    shl     rax, 5
    lea     r11, [r15 + rax + 16]       ; qseg = qs + n*32
    xor     ebp, ebp                    ; j = 0
    xor     r10d, r10d                  ; shift = 0 (per half)
.d2_sub:
    cmp     ebp, 4
    jae     .d2_next_half
    ; outsub = r12 + n*512 + j*128
    mov     eax, r9d
    shl     rax, 9
    lea     rsi, [r12 + rax]
    mov     eax, ebp
    shl     rax, 7
    add     rsi, rax
    ; --- first 16: scale[is_] ---
    movzx   eax, byte [r15 + r8]
    inc     r8
    mov     ebx, eax
    and     ebx, 15
    vcvtsi2ss xmm0, xmm0, ebx
    vmulss  xmm0, xmm0, xmm14           ; dl = d*(sc&15)
    shr     eax, 4
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm15           ; ml = dmin*(sc>>4)
    xor     edx, edx                    ; l = 0
.d2_l1:
    cmp     edx, 16
    jae     .d2_second
    movzx   eax, byte [r11 + rdx]
    mov     ecx, r10d
    shr     eax, cl
    and     eax, 3
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    vsubss  xmm2, xmm2, xmm1
    vmovss  [rsi + rdx*4], xmm2
    inc     edx
    jmp     .d2_l1
.d2_second:
    ; --- second 16: scale[is_], elems q[l+16] -> out+64 ---
    movzx   eax, byte [r15 + r8]
    inc     r8
    mov     ebx, eax
    and     ebx, 15
    vcvtsi2ss xmm0, xmm0, ebx
    vmulss  xmm0, xmm0, xmm14
    shr     eax, 4
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm15
    xor     edx, edx
.d2_l2:
    cmp     edx, 16
    jae     .d2_adv
    movzx   eax, byte [r11 + rdx + 16]
    mov     ecx, r10d
    shr     eax, cl
    and     eax, 3
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    vsubss  xmm2, xmm2, xmm1
    vmovss  [rsi + rdx*4 + 64], xmm2
    inc     edx
    jmp     .d2_l2
.d2_adv:
    add     r10d, 2                     ; shift += 2
    inc     ebp
    jmp     .d2_sub
.d2_next_half:
    inc     r9
    jmp     .d2_half
.d2_next_blk:
    add     r12, 1024
    inc     r14
    jmp     .d2_blk
.d2_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q3k(const void *row_ptr, float *out, uint64 K)
; rdi = packed row (K/256 blocks of 110B), rsi = out, rdx = K (mult of 256)
; block: hmask[32] | qs[64] | scales[12] | d fp16.
; regs: r12 outblk, r13 nb, r14 blk, r15 blkptr, rbp j, r8d is_, r9d n,
;       r10d m(bit), r11 qseg, rsi outsub, edx l; xmm14=d; scales16 on stack.
; NOTE: hmask re-read for both halves (32B total) -- ggml hm+=32/half reads
; into the next block; documented deviation, matches fixed Python oracle.
; ----------------------------------------------------------------------------
dequant_row_q3k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                     ; scales16[16] at [rsp]
    mov     r13, rdx
    shr     r13, 8                      ; nb
    mov     r12, rsi                    ; out base
    xor     r14d, r14d                  ; i = 0
.d3_blk:
    cmp     r14, r13
    jae     .d3_done
    mov     r15, r14
    imul    r15, 110
    add     r15, rdi                    ; blk
    movzx   eax, word [r15 + 108]
    vmovd   xmm14, eax
    vcvtph2ps xmm14, xmm14              ; d
    ; aux shuffle (ggml): words w0..w2 from scales[12], w3 = 0
    mov     eax, [r15 + 96]             ; w0
    mov     esi, [r15 + 100]            ; w1
    mov     edx, [r15 + 104]            ; w2 = tmp
    mov     ebx, edx                    ; tmp (rdi = row pointer, LIVE)
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 0x0f0f0f0f
    mov     r11d, ebx
    shr     r11d, 4
    and     r11d, 0x03030303
    shl     r11d, 4
    or      ecx, r11d
    mov     [rsp + 8], ecx              ; aux[2]
    mov     ecx, esi
    shr     ecx, 4
    and     ecx, 0x0f0f0f0f
    mov     r11d, ebx
    shr     r11d, 6
    and     r11d, 0x03030303
    shl     r11d, 4
    or      ecx, r11d
    mov     [rsp + 12], ecx             ; aux[3]
    mov     ecx, eax
    and     ecx, 0x0f0f0f0f
    mov     r11d, ebx
    and     r11d, 0x03030303
    shl     r11d, 4
    or      ecx, r11d
    mov     [rsp], ecx                  ; aux[0]
    mov     ecx, esi
    and     ecx, 0x0f0f0f0f
    mov     r11d, ebx
    shr     r11d, 2
    and     r11d, 0x03030303
    shl     r11d, 4
    or      ecx, r11d
    mov     [rsp + 4], ecx              ; aux[1]
    xor     r8d, r8d                    ; is_ = 0
    mov     r10d, 1                     ; m = 1
    xor     r9d, r9d                    ; n = 0
.d3_half:
    cmp     r9, 2
    jae     .d3_next_blk
    mov     eax, r9d
    shl     rax, 5
    lea     r11, [r15 + rax + 32]       ; qseg = qs + n*32
    xor     ebp, ebp                    ; j = 0 (shift = j*2)
.d3_sub:
    cmp     ebp, 4
    jae     .d3_next_half
    mov     eax, r9d
    shl     rax, 9
    lea     rsi, [r12 + rax]            ; outsub = r12 + n*512 + j*128
    mov     eax, ebp
    shl     rax, 7
    add     rsi, rax
    ; --- first 16: dl = d*(scales16[is_]-32) ---
    movsx   eax, byte [rsp + r8]
    inc     r8
    sub     eax, 32
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm0, xmm14           ; dl
    xor     edx, edx                    ; l = 0
.d3_l1:
    cmp     edx, 16
    jae     .d3_second
    movzx   eax, byte [r11 + rdx]
    mov     ecx, ebp
    shl     ecx, 1
    shr     eax, cl
    and     eax, 3
    movzx   ebx, byte [r15 + rdx]       ; hm[l] (re-read both halves; see header note); rdi=row ptr LIVE
    test    ebx, r10d
    jnz     .d3_nosub1
    sub     eax, 4                      ; q2 - 4
.d3_nosub1:
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    vmovss  [rsi + rdx*4], xmm2
    inc     edx
    jmp     .d3_l1
.d3_second:
    movsx   eax, byte [rsp + r8]
    inc     r8
    sub     eax, 32
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm0, xmm14
    xor     edx, edx
.d3_l2:
    cmp     edx, 16
    jae     .d3_adv
    movzx   eax, byte [r11 + rdx + 16]
    mov     ecx, ebp
    shl     ecx, 1
    shr     eax, cl
    and     eax, 3
    movzx   ebx, byte [r15 + rdx + 16]  ; hm[l+16]
    test    ebx, r10d
    jnz     .d3_nosub2
    sub     eax, 4
.d3_nosub2:
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    vmovss  [rsi + rdx*4 + 64], xmm2
    inc     edx
    jmp     .d3_l2
.d3_adv:
    shl     r10d, 1                     ; m <<= 1
    inc     ebp
    jmp     .d3_sub
.d3_next_half:
    inc     r9
    jmp     .d3_half
.d3_next_blk:
    add     r12, 1024
    inc     r14
    jmp     .d3_blk
.d3_done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q2k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; FP32 activations; K multiple of 256; row = (K/256)*84 packed bytes.
; Scalar unpack (like Q6_K). regs: rbx=blk, r9d=n, rbp=j, r8d=is_,
;   r11=xhalf, r12=xbase, r13=nb, r14=rows_left, r15=out_cur, esi=shift,
;   xmm14=acc, xmm15=d, xmm13=dmin
; ----------------------------------------------------------------------------
matmul_q2k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rcx
    shr     r13, 8                      ; nb = K/256
    mov     r14, r9
    sub     r14, r8                     ; rows_left
    jle     .m2_done
    mov     r12, rsi                    ; x base
    mov     rbx, r8
    imul    rbx, r13
    imul    rbx, 84
    add     rbx, rdi                    ; rbx = w_cur row start
    lea     r15, [rdx + r8*4]           ; r15 = out_cur
.m2_row:
    vxorps  xmm14, xmm14, xmm14         ; acc
    xor     r8d, r8d                    ; blk idx = 0
.m2_blk:
    cmp     r8, r13
    jae     .m2_store
    movzx   eax, word [rbx + 80]
    vmovd   xmm15, eax
    vcvtph2ps xmm15, xmm15              ; d
    movzx   eax, word [rbx + 82]
    vmovd   xmm13, eax
    vcvtph2ps xmm13, xmm13              ; dmin
    xor     r9d, r9d                    ; n = 0 (is_ recomputed as n*8+j*2 per sub-block)
.m2_half:
    cmp     r9, 2
    jae     .m2_next_blk
    mov     eax, r8d
    shl     rax, 10
    mov     ecx, r9d
    shl     ecx, 9
    lea     rax, [r12 + rax]            ; xhalf = x + blk*1024 + n*512
    add     rax, rcx
    mov     r11, rax                    ; r11 = xhalf
    mov     rax, r9
    shl     rax, 5
    lea     rax, [rbx + rax + 16]       ; qseg
    xor     ebp, ebp                    ; j = 0
    xor     esi, esi                    ; shift = 0 (per-half; esi survives inner loops)
.m2_sub:
    cmp     ebp, 4
    jae     .m2_next_half
    ; xsub = r11 + j*128 ; scales[is_] where is_ = n*8+j*2 (+1 for second)
    mov     eax, r9d
    shl     eax, 3
    mov     ecx, ebp
    shl     ecx, 1
    add     eax, ecx                    ; eax = is_
    movzx   edi, byte [rbx + rax]       ; scales[is_]
    mov     r10d, edi
    and     r10d, 15
    vcvtsi2ss xmm0, xmm0, r10d
    vmulss  xmm0, xmm0, xmm15           ; dl
    shr     edi, 4
    vcvtsi2ss xmm1, xmm1, edi
    vmulss  xmm1, xmm1, xmm13           ; ml
    mov     eax, ebp
    shl     rax, 7
    lea     rax, [r11 + rax]            ; xsub
    xor     edx, edx                    ; l = 0
.m2_l1:
    cmp     edx, 16
    jae     .m2_second
    mov     eax, r9d
    shl     eax, 5
    lea     rcx, [rbx + rax + 16]       ; qseg
    movzx   eax, byte [rcx + rdx]
    mov     ecx, esi
    shr     eax, cl
    and     eax, 3
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    vsubss  xmm2, xmm2, xmm1
    mov     eax, ebp
    shl     eax, 7
    lea     rax, [r11 + rax]            ; xsub
    vmovss  xmm3, [rax + rdx*4]
    vmulss  xmm2, xmm2, xmm3
    vaddss  xmm14, xmm14, xmm2
    inc     edx
    jmp     .m2_l1
.m2_second:
    mov     eax, r9d
    shl     eax, 3
    mov     ecx, ebp
    shl     ecx, 1
    add     eax, ecx
    inc     eax                         ; is_+1
    movzx   edi, byte [rbx + rax]
    mov     r10d, edi
    and     r10d, 15
    vcvtsi2ss xmm0, xmm0, r10d
    vmulss  xmm0, xmm0, xmm15
    shr     edi, 4
    vcvtsi2ss xmm1, xmm1, edi
    vmulss  xmm1, xmm1, xmm13
    xor     edx, edx
.m2_l2:
    cmp     edx, 16
    jae     .m2_adv
    mov     eax, r9d
    shl     eax, 5
    lea     rcx, [rbx + rax + 16]
    movzx   eax, byte [rcx + rdx + 16]
    mov     ecx, esi
    shr     eax, cl
    and     eax, 3
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    vsubss  xmm2, xmm2, xmm1
    mov     eax, ebp
    shl     eax, 7
    lea     rax, [r11 + rax]
    vmovss  xmm3, [rax + rdx*4 + 64]
    vmulss  xmm2, xmm2, xmm3
    vaddss  xmm14, xmm14, xmm2
    inc     edx
    jmp     .m2_l2
.m2_adv:
    add     esi, 2
    inc     ebp
    jmp     .m2_sub
.m2_next_half:
    inc     r9
    jmp     .m2_half
.m2_next_blk:
    add     rbx, 84
    inc     r8
    jmp     .m2_blk
.m2_store:
    vmovss  [r15], xmm14
    add     r15, 4
    dec     r14
    jnz     .m2_row
.m2_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q3k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; FP32 activations; K multiple of 256; row = (K/256)*110 packed bytes.
; Scalar unpack. regs like q2k + scales16 at [rsp]; rbx=blk, blk idx r8,
;   out_cur r15 (precomputed), xmm14=acc, xmm15=d
; ----------------------------------------------------------------------------
matmul_q3k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; scales16[16] at [rsp]
    mov     r13, rcx
    shr     r13, 8                      ; nb = K/256
    mov     r14, r9
    sub     r14, r8                     ; rows_left
    jle     .m3_done
    mov     r12, rsi                    ; x base
    mov     rbx, r8
    imul    rbx, r13
    imul    rbx, 110
    add     rbx, rdi                    ; rbx = w_cur row start
    lea     r15, [rdx + r8*4]           ; r15 = out_cur
.m3_row:
    vxorps  xmm14, xmm14, xmm14         ; acc
    xor     r8d, r8d                    ; blk idx = 0
.m3_blk:
    cmp     r8, r13
    jae     .m3_store
    movzx   eax, word [rbx + 108]
    vmovd   xmm15, eax
    vcvtph2ps xmm15, xmm15              ; d
    ; aux shuffle -> scales16 at [rsp]
    mov     eax, [rbx + 96]
    mov     esi, [rbx + 100]
    mov     edx, [rbx + 104]
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 0x0f0f0f0f
    mov     edi, edx
    shr     edi, 4
    and     edi, 0x03030303
    shl     edi, 4
    or      ecx, edi
    mov     [rsp + 8], ecx
    mov     ecx, esi
    shr     ecx, 4
    and     ecx, 0x0f0f0f0f
    mov     edi, edx
    shr     edi, 6
    and     edi, 0x03030303
    shl     edi, 4
    or      ecx, edi
    mov     [rsp + 12], ecx
    mov     ecx, eax
    and     ecx, 0x0f0f0f0f
    mov     edi, edx
    and     edi, 0x03030303
    shl     edi, 4
    or      ecx, edi
    mov     [rsp], ecx
    mov     ecx, esi
    and     ecx, 0x0f0f0f0f
    mov     edi, edx
    shr     edi, 2
    and     edi, 0x03030303
    shl     edi, 4
    or      ecx, edi
    mov     [rsp + 4], ecx
    xor     r9d, r9d                    ; n = 0
    mov     r10d, 1                     ; m = 1
.m3_half:
    cmp     r9, 2
    jae     .m3_next_blk
    mov     eax, r8d
    shl     rax, 10
    mov     ecx, r9d
    shl     ecx, 9
    lea     r11, [r12 + rax]            ; xhalf
    add     r11, rcx
    xor     ebp, ebp                    ; j = 0
.m3_sub:
    cmp     ebp, 4
    jae     .m3_next_half
    mov     eax, r9d
    shl     eax, 3
    mov     ecx, ebp
    shl     ecx, 1
    add     eax, ecx                    ; is_
    movsx   edi, byte [rsp + rax]
    sub     edi, 32
    vcvtsi2ss xmm0, xmm0, edi
    vmulss  xmm0, xmm0, xmm15           ; dl
    mov     eax, ebp
    shl     eax, 7
    lea     rax, [r11 + rax]            ; xsub
    xor     edx, edx                    ; l = 0
.m3_l1:
    cmp     edx, 16
    jae     .m3_second
    mov     ecx, ebp
    shl     ecx, 1
    mov     eax, r9d
    shl     eax, 5
    lea     rsi, [rbx + rax + 32]       ; qseg (rcx holds shift!)
    movzx   eax, byte [rsi + rdx]
    shr     eax, cl
    and     eax, 3
    movzx   edi, byte [rbx + rdx]       ; hm[l]
    test    edi, r10d
    jnz     .m3_ns1
    sub     eax, 4
.m3_ns1:
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    mov     eax, ebp
    shl     eax, 7
    lea     rax, [r11 + rax]
    vmovss  xmm3, [rax + rdx*4]
    vmulss  xmm2, xmm2, xmm3
    vaddss  xmm14, xmm14, xmm2
    inc     edx
    jmp     .m3_l1
.m3_second:
    mov     eax, r9d
    shl     eax, 3
    mov     ecx, ebp
    shl     ecx, 1
    add     eax, ecx
    inc     eax
    movsx   edi, byte [rsp + rax]
    sub     edi, 32
    vcvtsi2ss xmm0, xmm0, edi
    vmulss  xmm0, xmm0, xmm15
    xor     edx, edx
.m3_l2:
    cmp     edx, 16
    jae     .m3_adv
    mov     ecx, ebp
    shl     ecx, 1
    mov     eax, r9d
    shl     eax, 5
    lea     rsi, [rbx + rax + 32]
    movzx   eax, byte [rsi + rdx + 16]
    shr     eax, cl
    and     eax, 3
    movzx   edi, byte [rbx + rdx + 16]  ; hm[l+16]
    test    edi, r10d
    jnz     .m3_ns2
    sub     eax, 4
.m3_ns2:
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0
    mov     eax, ebp
    shl     eax, 7
    lea     rax, [r11 + rax]
    vmovss  xmm3, [rax + rdx*4 + 64]
    vmulss  xmm2, xmm2, xmm3
    vaddss  xmm14, xmm14, xmm2
    inc     edx
    jmp     .m3_l2
.m3_adv:
    shl     r10d, 1
    inc     ebp
    jmp     .m3_sub
.m3_next_half:
    inc     r9
    jmp     .m3_half
.m3_next_blk:
    add     rbx, 110
    inc     r8
    jmp     .m3_blk
.m3_store:
    vmovss  [r15], xmm14
    add     r15, 4
    dec     r14
    jnz     .m3_row
.m3_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
