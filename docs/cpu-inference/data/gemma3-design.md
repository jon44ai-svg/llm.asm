# WS22 PREP — Gemma 3 270M-it native support: design (no code applied)

Date: 2026-12-12. Status: **PREP/design only.** Companion:
`gemma3-patch-sketch.diff` (same directory, **not applied**).
Scope: run `models/gguf/gemma-3-270m-it-Q4_K_M.gguf` (242 MiB, present locally)
in the native asm engine via a new `.asmbin` artifact. No `shared/*.asm` or
exporter edits are made by this deliverable.

Sources read in full: `docs/cpu-inference/choosing-cpu-models.md`, `docs/cpu-inference/data/ws6-gguf-layout-probe.json` (Qwen3-0.6B reference layout), `shared/transformer.asm` (loader, layer loop, attention, KV store), `shared/constants.inc`, `shared/math.asm` (rmsnorm/softmax/silu/rope kernels), `scripts/export_weights.py`, `scripts/export_gguf.py`, `scripts/gguf_import.py`, `docs/cpu-inference/engine-extension-plan.md`, `docs/cpu-inference/data/ws5-specials-design.md`.

## 0. Corrections to the brief / upstream plan (proven, affect the design)

1. **Gemma 3 has NO softcapping.** Gemma 2 shipped attn/final logit
   softcapping (50.0 / 30.0); Gemma 3 removed it. The installed
   `transformers` 5.23 `Gemma3TextConfig` defaults are
   `attn_logit_softcapping = None`, `final_logit_softcapping = None`, and
   `eager_attention_forward` applies tanh-squash only `if softcap is not None`.
   The brief's "attention logit softcapping" and engine-extension-plan's
   "final logit softcapping" are Gemma-2 carry-overs. Design therefore carries
   softcap fields reserved-but-zero (§7) so a capped variant needs no format
   change; 270M-it ships them off.
2. **SWA window is 512, not 1024.** Proven from the local GGUF:
   `gemma3.attention.sliding_window = 512`.
3. **Full-attention period is not in the GGUF.** No per-layer type flag exists
   in the tensor table (all 18 layers have identical tensor sets). HF derives
   it from `_sliding_window_pattern = 6` (every 6th layer full → indices
   5, 11, 17 for 18 layers). This is an **assumption to verify by gate** (§10),
   so the format carries an explicit layer-type bitmask, not a period.
4. **`dim = 640` blocks the v3 packed path.** `640 % 256 != 0`, and the v3
   loader requires dim/hidden/q_dim multiples of 256 (`transformer.asm`
   `.v3_done` gates) while `export_gguf.quantize_q4k_rows` asserts `K % 256`.
   A verbatim/requantized v3 artifact is therefore impossible without K-padding
   machinery. The v1 artifact is **v2 Q8_0 row-split** instead (§8).
5. **The GGUF matrix types are `Q4_0_4_4` (81 tensors), `Q8_0` (10), `Q4_K`
   (27), `Q6_K` (9)** — and `gguf_import.tensor_f32` raises
   `NotImplementedError` on `Q4_0_4_4` (verified live). Dequantizing
   `Q4_0_4_4` is mandatory new exporter work and the hardest single risk (§8.2).
6. **Tokenizer is SentencePiece, not GPT-2 BPE.** GGUF kv: `tokenizer.ggml.model
   = "llama"`, `pre = "default"`, tokens+scores present, **no merges**,
   `add_bos_token = True`. `build_tokenizer_blob` (GPT-2 byte-unicode +
   merges) cannot consume it directly. Tokenizer support is phased **after**
   the weights gate, which runs on raw token ids (§8.4, §10).
7. **Dual RoPE theta is ambiguous in the GGUF.** GGUF carries only
   `gemma3.rope.freq_base = 1000000.0`. HF `Gemma3TextConfig` defaults are
   per-type: sliding layers theta 10000.0, full layers 1000000.0, with separate
   inv-freq buffers per type. Which one the GGUF/llama.cpp path uses for SWA
   layers cannot be settled locally; the format carries both thetas and the
   gate includes a flip experiment (§5.3, §10).

## 1. Model facts (proven from the local GGUF unless marked ASSUMED)

| Fact | Value | Source |
|---|---|---|
| arch | `gemma3` (text-only; no vision tensors) | GGUF kv `general.architecture`; tensor list |
| layers / dim / ff | 18 / 640 / 2048 | GGUF kv |
| heads / kv heads / head_dim | 4 / **1 (MQA)** / 256 (`key_length`=`value_length`=256) | GGUF kv |
| q_dim / kv_dim | 1024 / 256 | derived |
| vocab | 262144, `token_embd` Q8_0, tied (`output.weight` absent) | GGUF tensors |
| ctx (native) | 32768 | GGUF kv |
| rms eps | 1e-6 (all norms incl. QK) | GGUF kv |
| rope theta (full) | 1000000.0 | GGUF kv |
| rope theta (SW A) | 10000.0 **ASSUMED** (HF default) | transformers config default |
| sliding window | 512 | GGUF kv |
| full-attn layers | indices 5, 11, 17 **ASSUMED** (pattern 6) | HF `_sliding_window_pattern` |
| attn scaling | `query_pre_attn_scalar^-0.5 = 256^-0.5 = 1/16` = `head_dim^-0.5` | transformers `Gemma3Attention.scaling` |
| softcapping | **none** (`None`/`None`) | transformers config defaults |
| biases | none anywhere | GGUF tensors (no `*_bias`) |
| per-layer tensors | 13: `attn_norm, post_attention_norm, ffn_norm, post_ffw_norm` [640]; `attn_q_norm, attn_k_norm` [256]; `attn_q/k/v/output, ffn_gate/up/down` | GGUF tensors, all 18 layers identical sets/shapes |
| matrix types per layer | q,k,gate,up = Q4_0_4_4; v = Q8_0; o = Q4_K; down = Q6_K | GGUF tensors |
| specials | bos `<bos>`=2, `<start_of_turn>`=105, `<end_of_turn>`=106, `<eos>`=1; GGUF `eos_token_id=106`, `bos=2`, `pad=0`, `unk=3` | GGUF kv / token list |

HF-semantics proven from installed `transformers` 5.23 source
(`Gemma3RMSNorm`, `Gemma3DecoderLayer`, `Gemma3MLP`, `Gemma3Attention`,
`Gemma3TextModel`, `eager_attention_forward`, `apply_rotary_pos_emb`):
norm = `x * rsqrt(mean(x²)+eps) * (1 + w)`; decoder-layer order (§2);
GeGLU with `gelu_pytorch_tanh`; q/k RMSNorm then rotate-half RoPE;
embedding scaled by `sqrt(hidden_size)`; tied lm_head unscaled.

## 2. Block diagram and equations

```
x = embed[token] * sqrt(dim)                      # sqrt(640) ≈ 25.298, lookup only
for l in 0..17:
    # --- attention sublayer (post-normed before residual) ---
    h  = RMSNorm1p(x, attn_norm)                  # pre-norm
    q  = Wq h  → per-head RMSNorm1p(q_norm)       # head_dim 256, in place
    k  = Wk h  → per-head RMSNorm1p(k_norm)
    k  = RoPE(k, theta_l) ; q = RoPE(q, theta_l)  # theta_l per layer type (§5.3)
    store k,v → KV cache at slot pos
    h  = Attn(q, k_cache[t0..pos], v_cache[t0..pos])   # t0: SWA window or 0 (§6)
    h  = RMSNorm1p(Wo h, post_attention_norm)     # POST-norm on branch output
    x  = x + h
    # --- MLP sublayer (same sandwich) ---
    h  = RMSNorm1p(x, ffn_norm)                   # pre_ffw_norm
    h  = Wdown( gelu_tanh(Wgate h) * (Wup h) )    # GeGLU, hidden 2048
    h  = RMSNorm1p(h, post_ffw_norm)              # POST-norm on branch output
    x  = x + h
x = RMSNorm1p(x, output_norm)                     # final norm
logits = Embed^T x                                # tied, NOT scaled
```

Differences vs the current Qwen3 loop (`transformer.asm` 3a–3h): the two
post-branch RMSNorms (new), GeGLU instead of SwiGLU, embed scaling, dual
RoPE theta, SWA masking. QK-Norm placement/order, split-half RoPE, GQA
grouping (`kv_h = h / 4`, incl. the MQA case `n_kv_heads=1`), and the
`1/sqrt(head_dim)` scale all match existing kernels unchanged.

## 3. Norm placements and the `(1 + w)` convention

Six norm applications per layer, all `float * (1 + weight)` after the
unit-RMS normalize (proven above; GGUF stores the raw zero-init parameter —
e.g. layer-0 `attn_norm` mean +13.47, `output_norm` mean +26.42, q/k norms
mixed-sign, consistent with `(1+w)` usage).

**Decision: fold `+1` into the stored weights in the exporter**
(`w_effective = 1 + w_raw` for all six per-layer norms and the final norm).
`rmsnorm_avx2` (`shared/math.asm:378`) stays byte-identical; Qwen artifacts
are unaffected. A `rmsnorm1p` kernel variant is rejected: folding is free at
export time and keeps one norm kernel to validate. `verify_ref.py`, if
extended, must treat `.asmbin` norm bytes as effective weights (no `+1`).

Placement in the loop (the two post-norms act on the *branch output buffer*
`buf_xb` in place, then the existing residual `vec_add` runs — in-place
rmsnorm with `out == x` is already supported, `math.asm:376`):

| Norm | Input | Output buffer | Site |
|---|---|---|---|
| `attn_norm` | `buf_x` | `buf_xb` | existing 3a |
| `attn_q/k_norm` | `buf_q`/`buf_k` per head | in place | existing 3c (gate: dual-flag OR `CTX_QK_NORM`) |
| `post_attention_norm` | `buf_xb` (Wo out) | in place | **new**, between 3g matmul and residual add |
| `ffn_norm` | `buf_x` | `buf_xb` | existing 3h head (recipe pointer changes) |
| `post_ffw_norm` | `buf_xb` (Wdown out) | in place | **new**, between down matmul and residual add |
| `output_norm` | `buf_x` | in place | existing final norm |

eps is `CTX_RMS_EPS` (1e-6 from header) for every site — no per-norm eps.

## 4. GeGLU details

`h = Wdown( gelu_pytorch_tanh(Wgate·x) ⊙ (Wup·x) )`, sizes gate/up
`[2048, 640]`, down `[640, 2048]` — identical shapes/fusion to the current
SwiGLU except the activation. New kernel `gelu_mul_avx2(gate_inout, up, n)`
in `shared/math.asm`, structurally cloned from `silu_mul_avx2` (same
register-preservation contract around `fast_expf_avx2`: only ymm0–5 clobbered):

```
gelu_tanh(x) = 0.5·x·(1 + tanh( √(2/π)·(x + 0.044715·x³) )),  √(2/π)=0.7978845608028654
tanh(z)      = 1 − 2/(exp(2z)+1),  z clamped to [−10, 10] before exp
out          = gelu_tanh(gate) * up
```

Gate branch in 3h: `gemma ? gelu_mul_avx2 : silu_mul_avx2` (flag-tested once
per layer, outside any inner loop). Accuracy target: max abs err < 1e-5 vs
the float64 formula over |x| ≤ 30 (unit-testable in the gate, §10).

## 5. Attention

### 5.1 Order (unchanged kernels)
Fused QKV matmul (3b) → per-head QK RMSNorm (3c) → split-half RoPE on Q,K
(3d). Gemma's `apply_rotary_pos_emb` is rotate-half, i.e. split-half NeoX —
the same convention `rope_apply_avx2` implements. No kernel change.

### 5.2 Scale
`att_scale = 1/sqrt(head_dim)` as today. For 270M this equals HF's
`query_pre_attn_scalar^-0.5` (both 256). **Assumption flagged:** other Gemma3
sizes also use head_dim 256, so no header att-scale field is added; if a
future size diverges, it needs a field (noted, not built).

### 5.3 RoPE theta per layer type (ASSUMED 10000 for SWA — gate decides)
HF keeps separate inv-freq tables: full theta 1e6, sliding theta 1e4.
Implementation without new arena buffers: track current-theta in a stack
local; at layer top, if the needed theta differs, re-run
`init_rope_freqs(buf_inv_freq, head_dim, theta)` +
`compute_rope_cs(...)` for this `pos` (128 doubles + one cs pass; happens ≤ a
few times per token, typically 2 switches). SKIP entirely when not gemma or
when `theta_swa == theta_full`. The value itself is a header field, so the
gate's A/B experiment (§10) is a re-export, not a code change.

### 5.4 SWA pattern
Window `W = 512` (GGUF-proven). Full layers **ASSUMED** {5, 11, 17}
(pattern 6). Format carries `swa_full_mask` (bit l = full attention) rather
than a period, so any pattern is representable and a wrong guess is data,
not code. Masked key range for query position `p` on a sliding layer:
`t ∈ [max(0, p−W+1) .. p]` (HF: `0 ≤ i−j < W`). **Off-by-one risk** is
explicitly gated with a >512-token prompt (§10).

### 5.5 Softcapping — none for Gemma 3 (reserved fields only)
Formula, if a future capped variant appears (Gemma-2 style):
`cap·tanh(score/cap)` per attention score pre-softmax, and
`cap·tanh(logit/cap)` on final logits pre-sampling. Sites would be the
score loop in `gqa_attn_range`/legacy path and post-LM-head in
`transformer_forward`. 270M-it: `attn_softcap = final_softcap = 0` = off;
the sketch leaves marked TODO branches, not hot-loop cost.

## 6. KV-cache implications — DECISION: masked full cache (v1)

**Decision: keep the existing layout** `cache[l, kv_h, pos, hd]` at full
`max_seq` slots for every layer; sliding layers simply start their score/V
loops at `t0 = max(0, pos−W+1)` with compact score indexing `scr[t−t0]`.
K/V pointers offset by `t0·head_bytes`; loop count `pos−t0+1`. Full layers
use `t0 = 0` — byte-identical to today, so the Qwen regression surface is
only the (zero) `t0` computation.

Rationale:
- Compute is already minimal: masked reads touch exactly the window's
  512 keys — identical dot-product count to a ring buffer. The ring saves
  *memory*, not time.
- A ring buffer breaks the contiguous head-major scan that FAST_Q8
  `tp_gqa_attn`/`gqa_attn_range` relies on (scores `0..pos`, `+head_bytes`
  steps): reads become two-segment, stores become `pos % W`, in both the
  parallel kernel (`threads.asm`, not yet read this session) and the legacy
  inline path. Real regression risk on the hot path for zero gate benefit.
- Memory is affordable: KV/token = 18 layers × 1 kv-head × 256 × 4 B × 2
  (K+V) = **36 KiB/token** → 144 MiB @ 4K ctx, 288 MiB @ 8K, 1.125 GiB @
  32K. With a ~295 MiB v2 artifact (§8) even native 32K ctx fits the 6 GiB
  box; the exporter's default `--max-seq-len 4096` (min with native ctx)
  keeps the gate artifact small. The engine is token-by-token (no separate
  prefill kernel), so prefill/decode share the masking logic.

Upgrade path (post-gate, only if long-ctx RSS becomes the binding
constraint): per-layer slot counts (`W` for sliding, `max_seq` for full —
saves ~103 MiB @4K, ~900 MiB @32K), store slot `pos % W`, two-segment score
loop in `gqa_attn_range` + legacy path. Estimated touchpoints listed in
§9; deliberately not v1.

## 7. Format changes (header + CTX) — append-only, flag-gated

New flag `HDR_FLAG_GEMMA3 = 32` (bits 1/2/4/8/16 taken). The gemma block
lives in the WS5 extension's reserved tail (bytes 156–255, currently zero,
`constants.inc:99-106`), gated by flag 32. Version stays 2 (weights format
unchanged; arch difference is flag-expressed, as with WS2 tags).

Header bytes 156–183 (only when flag 32 set; file must be ≥256 B — the WS5
specials block is required too, exporter always writes both):

| Bytes | Field | Rule |
|---|---|---|
| 156–159 | `swa_window` u32 | 0 = no SWA masking (all full); else W |
| 160–163 | `swa_full_mask` u32 | bit l = layer l is full attention; bits ≥ n_layers must be 0 |
| 164–167 | `rope_theta_swa` f32 | sliding-layer theta; ignored unless DUAL_ROPE |
| 168–171 | `emb_scale` f32 | embedding lookup scale (√dim); 0 = off |
| 172–175 | `attn_softcap` f32 | 0 = off (270M: 0) |
| 176–179 | `final_softcap` f32 | 0 = off (270M: 0) |
| 180–183 | `gemma_flags` u32 | bit0 DUAL_NORM, bit1 GEGLU, bit2 EMB_SCALE, bit3 DUAL_ROPE |

CTX appends (`CTX_SIZE` 440 → **472**, u32-packed at the tail after
`CTX_NL2` @436; 4 B pad @468 keeps the size note explicit):

| Field | Offset | Type | Loader default (flag clear) |
|---|---:|---|---|
| `CTX_SWA_WINDOW` | 440 | u32 | 0 |
| `CTX_SWA_FULL_MASK` | 444 | u32 | 0 |
| `CTX_ROPE_THETA_SWA` | 448 | f32 | 0 (= use `CTX_ROPE_THETA`) |
| `CTX_EMB_SCALE` | 452 | f32 | 0 (= off) |
| `CTX_GEMMA_FLAGS` | 456 | u32 | 0 |
| `CTX_ATTN_SOFTCAP` | 460 | f32 | 0 (= off) |
| `CTX_FINAL_SOFTCAP` | 464 | f32 | 0 (= off) |
| `CTX_SIZE` | **472** | | (+4 B pad) |

Loader rules (fail loud, WS5 style): flag 32 set ⇒ specials flag must also
be set and `file_size ≥ 256`; `swa_full_mask >> n_layers == 0` (guard
`n_layers ≥ 32` → reject); DUAL_ROPE ⇒ `rope_theta_swa > 0`; EMB_SCALE ⇒
`emb_scale > 0`. Defaults are written unconditionally first (bss is
zeroed, but explicitness protects any future re-init path). The one-layer
minimum-payload check (`transformer.asm` ~545) gains the two extra
`dim`-norms when DUAL_NORM is set: norms bytes
`(4·dim + 2·head_dim)·4` instead of `(2·dim + 2·head_dim)·4`.

Compatibility: flag-clear legacy files (v1/v2/v3 Qwen, SmolLM2) → all-zero
CTX fields → today's behavior exactly. A flag-32 file on an *old* loader
loads weights but misaligns norms (garbage output, no crash — same accepted
degradation class as WS5 specials); documented, not prevented.

Per-layer `.asmbin` layout under DUAL_NORM (exporter and engine recipe must
agree; sketch fixes this order): `attn_norm, attn_q_norm, attn_k_norm,
post_attention_norm, ffn_norm, post_ffw_norm` (F32, no inter-norm padding —
mirrors today's 4-norm block), then the 7 matrices with `pad64` before each
exactly as today. Fixed stride is preserved (all layers same shapes).

## 8. Exporter design — new `scripts/export_gemma3.py`

New script (imports `gguf_import.GGUF` and `export_weights` helpers); the
frozen `export_gguf.py`/`export_weights.py` are not edited in PREP. The
implementation workstream may later fold this in, but a dedicated script is
the smallest-blast-radius start (it asserts gemma3 arch and refuses others).

### 8.1 Artifact decision: v2 Q8_0 row-split (not v3 packed)
Dequantize every matrix to f32 in Python, requantize with the existing
`quantize_matrix_q8_0_row_split(w, "fp16")` → `.asmbin` v2, flags =
TIED|QK_NORM|FP16_SCALES|SPECIALS|GEMMA3, version 2. All K values
(640/1024/2048) are multiples of 32 and ≤ `Q8_MAX_K` ✓; `head_dim` 256
multiple of 32 ✓ (note: Q8 activations are the engine's existing v2 path,
so `tp_matmul_q8_0` serves every GEMM — no new matmul kernel).
Estimated size: embed 262144×(640+40) B ≈ 178 MB; layers 18 × ≈5.9 MB ≈
106 MB; tokenizer ≈ 9 MB → **≈295 MB**, mmap'd. Decode speed will trail
llama.cpp Q4_K_M (~48 tok/s) roughly with bytes/token; that is accepted for
the gate (speed work = the existing Q4_K INT8 kernel track, out of scope).

### 8.2 `Q4_0_4_4` dequant (hardest exporter item)
81 of 126 matrix tensors (q,k,gate,up × 18 + embed-adjacent none). Plain
`Q4_0` is `{fp16 d; uint8 qs[16]}` per 32 elems (18 B/block). The `4_4`
variant (ggml type 6 per `gguf_import.TYPE_NAME`) interleaves blocks across
4 rows (`block_q4_0_4x4`: 4 scales + 4×16 B nibble blocks per 128-elem
superblock) — **exact field order to confirm at implementation** against a
local ggml header if present, else from ggml docs/memory, then proven by
the end-to-end gate (§10) and by sanity checks (per-row norm distribution
vs the Q8_0/Q4_K/Q6_K tensors from the same file). Implementation must
assert consumed byte length equals `gguf._tensor_bytes(dims, typ, total)`
for type 6 before trusting the layout. Until this lands, no artifact can be
built at all — it is step 1 of implementation.

### 8.3 Norms, embed, streaming
- Norms: read F32, store `1 + w` (§3), assert shapes `[640]`×4 + `[256]`×2
  per layer and `[640]` final.
- Embed: Q8_0 in GGUF, 262144×640 f32 = 671 MB if materialized. **Stream in
  row chunks** (≤8192 rows): dequant chunk → `quantize_matrix_q8_0_row_split`
  → write. Do **not** fold `√dim` into embed row scales: the matrix is tied
  lm_head, and scaling rows would sharpen all logits by 25.3× (argmax-safe
  but sampling-wrong). Scale happens at lookup (§9).
- Gemma header block: window 512 and mask `(1<<5)|(1<<11)|(1<<17)` from
  CLI defaults `--swa-pattern 6` (derives mask), `--swa-rope-theta 10000.0`
  (ASSUMED, §5.3), `emb_scale = sqrt(640)`, softcaps 0. `--max-seq-len`
  default 4096, clamped to native 32768, same convention as other exporters.
- Specials (WS5 carried ids): `im_start=105` (`<start_of_turn>`),
  `im_end=106` (`<end_of_turn>`), think = absent sentinel, `nl`/`nl2` =
  ids of `Ċ`/`ĊĊ` pieces (TODO confirm present in gemma vocab; tokenizer
  phase, §8.4), `eos_1=106` (GGUF eos), `eos_2=1` (`<eos>`). The existing
  `resolve_specials_gguf` raises for gemma (no `<|im_start|>`) — the new
  script resolves gemma specials directly from `tokenizer.ggml.tokens`
  indices + kv eos, failing loud if absent.

### 8.4 Tokenizer (phase 2 — not needed for the weights gate)
The weights gate (§10) runs `--raw` with explicit ids. Full text support
needs, in order: (a) a tokenizer blob whose `byte_to_tok` maps byte b →
id of piece `<0x{b:02X}>` (gemma byte-fallback tokens), `tok_bytes` =
detokenized piece bytes (`▁`→space); (b) SPM→BPE merge reconstruction from
GGUF pieces+scores (sort by score, greedy split into already-known pieces —
the standard tokenizers-lib conversion), gated by id-equality vs
llama.cpp tokenization on a battery (digits split singly by the gemma
pre-tokenizer regex, punctuation, unicode/emoji → byte fallback);
(c) pre-tokenizer replication (digit splitting etc.) in `tokenizer.asm` if
(b) shows boundary mismatches; (d) chat template: `<bos><start_of_turn>`
role turns — `tok_build_chat_prompt` is Qwen-shaped and needs a gemma
variant (front-end workstream). None of this blocks the weights gate.

## 9. Engine changes (summary; sketch in companion diff)

1. `constants.inc`: `HDR_FLAG_GEMMA3 32`, `HDR_GEMMA_*` offsets 156–183,
   `CTX_*` appends, `CTX_SIZE 472`.
2. `transformer.asm` loader: gemma block load/validate/defaults after the
   WS5 specials block; min-payload norm count under DUAL_NORM.
3. `transformer_forward`: stack frame 136 → 152 B (new locals:
   `p_post_attn_norm`, `p_post_ffw_norm`, `t0`, `cur_is_swa`); DUAL_NORM
   recipe branch (6 norm pointers, §7 order); embed-scale application after
   `.emb_done` (new `vec_scale_f32_avx2` in `math.asm`, or in-place saxpy
   trick — sketch marks the choice TODO); per-layer RoPE-theta switch (§5.3);
   post-attn/post-ffw rmsnorms (§3); GeGLU branch (§4); per-layer `t0`
   computation passed to attention.
4. Attention API: `tp_gqa_attn` (threads path) and legacy inline path both
   gain `t0` — compact scores `scr[t−t0]`, K/V base `+ t0·head_bytes`, count
   `pos−t0+1`. `t0 = 0` reproduces today exactly. Softcap branches reserved
   TODO (off for 270M). Exact `tp_gqa_attn` register signature: TODO read
   `shared/threads.asm` at implementation (not read in PREP).
5. `math.asm`: `gelu_mul_avx2` (§4), `vec_scale_f32_avx2` (n multiple of 8).

## 10. Gate plan

**Artifact:** `models/gemma3-270m-it-q8_0.asmbin` (v2, ~295 MB) from
`export_gemma3.py --gguf models/gguf/gemma-3-270m-it-Q4_K_M.gguf`, default
`--max-seq-len 4096`. Runs serial on an idle host (load < 0.2), 4 threads.

**Oracle:** llama.cpp on the local Q4_K_M GGUF (same machine/binary family
used for prior benches), greedy. Weights differ only by our Q8_0 requant of
the dequantized Q4_K_M values (corr expected ≥0.999 — same class as the
0.997 Q6_K→Q4_K requant baseline in `export_gguf.py`).

**Phase 1 — weights (raw ids, no tokenizer/chat):**
1. Fixed prompt as explicit ids (e.g. a short English sentence tokenized by
   llama.cpp `--tokens` dump or `llama-tokenize`): compare **greedy next
   32 token ids**. Pass: ≥30/32 match (near-tie flips allowed), and
   full-logit-vector cosine at the final prompt position ≥ 0.999 (or top-5
   logits within 0.05 abs if only top-k is dumpable — TODO confirm the
   local llama.cpp logits-dump flag at implementation; fallback oracle is
   greedy-id match + `verify_ref.py --compare-asm` if extended).
   Hard fail: cos < 0.995 or <24/32 → layer-bisect with `verify_ref.py`.
2. **Theta experiment (if 1 fails):** re-export with `--swa-rope-theta
   1000000.0` (GGUF-literal) and repeat. Whichever passes is recorded in the
   exporter default. (Designed-in A/B; §5.3.)
3. **SWA experiment:** prompt >512 tokens (e.g. 600-token repeated text):
   final-position logits/greedy vs llama.cpp. Pass bar as in (1). Catches
   window off-by-one and wrong full-mask independently of short-prompt fate.
4. Kernel unit check: `gelu_mul_avx2` vs float64 reference, max err < 1e-5.

**Phase 2 — tokenizer/chat:** prompt ids equal llama.cpp tokenization on
the §8.4 battery; BOS prepended; engine stops on 106; a chat turn via
`<start_of_turn>` template produces text (smoke only — model quality is
4/10 on the repo battery, `choosing-cpu-models.md` §7c; no quality bar).

**Regression (must be bit-identical greedy prefixes):** existing
`models/qwen3-0.6b-q8_0.asmbin` (v2) and `models/qwen3-0.6b-q4k.asmbin`
(v3) on the standard prompt, plus SmolLM2 artifact if present — all
flag-clear paths unchanged.

## 11. Risks and implementation order

| # | Risk / unknown | Impact | Mitigation |
|---|---|---|---|
| 1 | `Q4_0_4_4` dequant layout wrong | no artifact / garbage | byte-length assert; layout confirm step; phase-1 gate bisects |
| 2 | SWA rope theta (1e4 vs 1e6) | wrong logits from layer 0 | header field + designed A/B (§10.2) |
| 3 | Full-layer mask assumption (pattern 6) | wrong logits | mask in header; gate; flip bits in re-export |
| 4 | SWA window off-by-one | subtle drift >512 tok | dedicated >512 gate (§10.3) |
| 5 | SPM tokenizer reconstruction | text path only | phased after weights gate (§8.4) |
| 6 | `tp_gqa_attn` signature churn | regression risk | `t0=0` default reproduces today; Qwen regression gate |

Order: (1) `dequant_q4_0_4x4` + corr sanity → (2) `export_gemma3.py` v2
artifact → (3) constants/loader → (4) forward (norms, GeGLU, embed scale,
dual theta, SWA `t0` both attention paths) → (5) phase-1 gate →
(6) tokenizer/chat phase → (7) regression gate. Estimated engine diff:
~180 lines asm + 2 small kernels; exporter ~250 lines. The patch sketch in
`gemma3-patch-sketch.diff` is the starting point, with uncertain hunks
marked `TODO`.
