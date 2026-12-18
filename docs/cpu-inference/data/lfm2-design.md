# WS20 PREP — LFM2 / LFM2.5-350M support design (llmasm CPU engine)

**Status: design only. Nothing here is implemented.** Companion sketch:
[`lfm2-patch-sketch.diff`](lfm2-patch-sketch.diff) (plausible, not applied; uncertain
hunks marked `TODO`).

## 0. Evidence base and its limits (read first)

What this design rests on, in descending order of authority:

1. **Repo-local, verified by reading code/docs in this session**
   - `shared/transformer.asm` — `model_init` loader gates (lines 125–603), the fixed
     `.layer_lp` recipe walk (lines 932–1047), fused QKV (1057–1085), optional QK-Norm
     loop (1087–1122), RoPE (1124–1137), head-major KV store (1147–1182), `tp_gqa_attn`
     call (1184–1192), output proj + residual (1322–1351), SwiGLU MLP (1353–1421),
     final norm + tied LM head (1426–1451), arena allocator (616–728).
   - `shared/matmul.asm` — reusable kernels: `tp_matmul_q8_0`, `tp_matmul_kquant`
     (Q4_K/Q6_K/Q5_K/Q2_K/Q3_K ranges), `dequant_row_*`, `dot_f32_avx2`,
     `saxpy_f32_avx2`; v3 packed kernels need K multiple of 256.
   - `shared/constants.inc` — header layout (base 128 B + WS5 specials ext to 256 B,
     bytes 156–255 reserved zero), `HDR_FLAG_*` bits 1/2/4/8/16 taken, `CTX_*` struct
     (append-only convention, `CTX_SIZE` 440), tag words in the v3 kind table.
   - `scripts/export_gguf.py` — arch-prefix selection (`qwen3` vs `llama`, lines
     228–245), tensor-probe for QK-Norm, `LAYER_MATS` recipe (256–264), homogeneity
     rule + `--requantize-q4k`, uniform `layer_stride` with `pad64`, kind-table tail,
     header patch pattern at byte 112.
   - Prior assessments: `docs/cpu-inference/lfm2-350m-assessment.md` (16 layers =
     10 double-gated convolution blocks + 6 GQA blocks; cannot be loaded/exported
     today), `docs/cpu-inference/finetuning-and-asmbin.md` (no `q_norm`/`k_norm`;
     32,768 ctx; 65,536 vocab), `docs/cpu-inference/engine-extension-plan.md`
     (WS20 conv kernels, WS21 arch id + exporter; "per-head output norms, gated
     attention"), `docs/cpu-inference/sources.md` (LFM2.5-350M: `Lfm2ForCausalLM`,
     16 layers, dim 1024, heads 16 / kv 8, vocab 65,536).

2. **NOT available — the single biggest gap.** The brief pointed at
   `docs/cpu-inference/data/ws6-gguf-layout-probe.json` for LFM2 tensor names, but
   that file contains **only two Qwen3 entries** (Qwen3-0.6B Q4_K_M and Q8_0). There
   is no LFM2 entry: no tensor names, no types, no per-layer spans, no `lfm2.*` kv
   dump. Web access was also unavailable during prep (search credits exhausted;
   direct fetches timed out). Therefore every LFM2-specific name/shape below is a
   **hypothesis to be settled by Gate G0** (§8), which is cheap: it only dumps the
   local GGUF through the existing `scripts/gguf_import.py` reader — no engine code.
   Hypotheses are labelled `[H]`; repo-verified facts are unlabelled.

3. **Local model files** (per `docs/cpu-inference/progress/top5.json`):
   `models/gguf/LFM2-350M-Q4_K_M.gguf` and `models/gguf/LFM2.5-350M-Q4_K_M.gguf`
   (~219 MiB each). Both share arch `lfm2`; the design targets both, gated on
   LFM2.5-350M first (the assessed one).

## 1. Model identity and dimensions

| Quantity | LFM2.5-350M | Source / status |
|---|---|---|
| arch (GGUF string) | `lfm2` | repo docs; kv prefix presumably `lfm2.` `[H]` |
| layers | 16 = **10 conv + 6 attention** | `lfm2-350m-assessment.md` verdict; **which indices are attention is unknown — G0** |
| hidden dim `D` | 1024 | sources.md |
| heads / kv heads | 16 / 8 (GQA ratio 2) | sources.md |
| head_dim | 64 (= D/heads, if no explicit `key_length`) | derived; G0 must check GGUF kv |
| q_dim / kv_dim | 1024 / 512 | derived |
| vocab | 65,536 | sources.md + finetuning doc |
| context | 32,768 | finetuning doc |
| FFN hidden | ~2560 `[H]` | **unknown locally — G0** (GGUF `lfm2.feed_forward_length`) |
| conv dim `C`, kernel `Kc` | `C = D`?, `Kc = 3` `[H]` | **unknown locally — G0** |
| tied embeddings | yes `[H]` | G0 (`output.weight` presence) |
| q/k norm | **absent** | finetuning doc §2 table |
| per-head output norm | present `[H]` (task brief + engine-extension-plan) | G0 (tensor probe) |
| gated attention | mentioned in engine-extension-plan | G0 (probe for a gate tensor) |
| RMS eps, RoPE theta | from GGUF kv | G0; exporter already reads both generically |
| licence | `lfm1.0` (not Apache/MIT) | finetuning doc — flag before redistributing artifacts |

Both 350M variants are expected to share the same recipe; treat any per-model
difference (dims, kind pattern, quant types) as data read from the GGUF, never as
hardcoded constants beyond the arch branch.

## 2. The layer-kind map (the core structural change)

Today `.layer_lp` assumes every layer is attention+MLP and computes 11 tensor
pointers by fixed recipe from `CTX_LAYERS_PTR + l*CTX_LAYER_STRIDE`
(`shared/transformer.asm:937-1047`). LFM2 has **two layer kinds**, identical in the
MLP sub-block and different in the mixer sub-block:

```
kind=ATTN (6 of 16):  x += O( out_norm_per_head( GQA( RoPE(Q,K), V ) ) );  x += MLP(x)
kind=CONV (10 of 16): x += OutProj( silu( DWConv( InProj(x) ) ) * gate ); x += MLP(x)
```

Design decisions (chosen to minimise loader/executor churn):

- **Kind is data, not pattern.** A per-layer kind byte table (see §6) is written by
  the exporter from a tensor-presence probe and validated by the loader. No
  assumption like "every 3rd layer is attention" is baked in — the exact pattern
  for 350M is a G0 output (counts 10/6 only are known).
- **Uniform layer stride (v1).** The exporter pads each layer payload to one stride
  = max(attn payload, conv payload). The existing `l * CTX_LAYER_STRIDE` walk then
  works unchanged for both kinds; only the within-layer recipe branches. Cost is a
  few MB of zero padding in a 219 MiB model. A per-layer offset table is a possible
  v2 optimisation, explicitly out of scope.
- **MLP is shared code.** Both kinds execute the identical
  `rmsnorm → fused gate+up → silu_mul → down → residual` sequence (current
  `transformer.asm:1353-1421`). The conv branch jumps **into** that sequence at the
  post-norm step; the attention branch falls through into it as today.
- **KV cache is compacted by attention-slot, not layer index.** Only attention
  layers allocate cache. A running `attn_slot` counter (0..5) replaces `l` in the
  KV base computation (current lines 1141–1145). `tp_gqa_attn` is untouched — it
  already takes `layer_kv_base` as a parameter. (Alternative: keep `l`-indexing and
  waste 10/16 of the KV arena. Rejected: at max_seq 8192 the waste is real memory
  on a 6 GiB host, and slot compaction is a 3-line change.)
- **Conv state is a new arena buffer**, sized `n_conv * C * (Kc-1)` floats
  (10·1024·2·4 B ≈ 80 KiB at hypothesised dims — negligible).

## 3. Attention-layer block diagram (kind=ATTN, 6 layers)

```
x_res = x
h     = RMSNorm(x, attn_norm)                                  [dim]
Q = h @ Wq^T   [q_dim]      K = h @ Wk^T  [kv_dim]   V = h @ Wv^T  [kv_dim]
        └─ one fused tp_matmul call as today (transformer.asm:1057-1085);
           exporter writes Wq,Wk,Wv contiguously in recipe order.
        └─ NO q/k RMSNorm (absent in LFM2 — finetuning doc). The existing
           CTX_QK_NORM gate (HDR_FLAG_QK_NORM clear) already skips §3c.
Q,K   = split-half (NeoX) RoPE(Q), RoPE(K)                     [reuse :1124-1137]
store K,V into cache[attn_slot] at pos                          [reuse :1147-1182,
                                                                 slot instead of l]
A     = GQA attention(Q, cache[attn_slot])  -> buf_att_out      [q_dim]
        [reuse tp_gqa_attn :1184-1192; scale 1/sqrt(head_dim), ratio 2]
A     = per-head RMSNorm(A, attn_out_norm)   per head over head_dim  ← NEW (P3)
        weight shape [head_dim], one weight vector shared by all heads [H]
x     = x_res + A @ Wo^T                                        [dim]
        [reuse :1322-1351]
x     = x + MLP(x)   (post-norm = ffn_norm, fused gate+up, silu_mul, down)
```

Notes:

- **Per-head output norm placement is forgiving.** RMSNorm over each head's
  `head_dim` slice is independent per head, so applying it per-head before
  concatenation ≡ applying it to slices of the concatenated buffer. The design
  applies it to `buf_att_out` slices in place (a loop copied from the existing
  QK-Norm loop at `transformer.asm:1090-1106`, weight pointer swapped). Whether
  upstream applies it pre- or post-concat is therefore **not** a correctness risk;
  only its position relative to `Wo` matters, and both readings place it before
  `Wo`. `[H]` on weight length: if G0 shows the weight is `[q_dim]` instead of
  `[head_dim]`, it is a plain full-width RMSNorm — same loop with one iteration;
  the exporter/loader must record which (add a flag bit or infer from stored
  length in the layer recipe — see §6).
- **"Gated attention"** (engine-extension-plan) is unresolved locally. If G0 finds
  a gate tensor on attention layers (e.g. an extra projection whose sigmoid
  multiplies `A` before the output norm), the hook is: one extra fused matmul row
  block + a sigmoid-mul primitive (P4). If no such tensor exists in the 350M
  GGUFs, this line item is dropped. The patch sketch reserves the slot but guards
  it behind the probe result. `[TODO-G0]`
- RoPE cos/sin are computed once per token before the layer loop (line 920–927)
  and simply unused by conv layers. Keep as-is for v1 (cost is trivial at
  head_dim 64); do not add a lazy path.

## 4. Convolution-layer block diagram (kind=CONV, 10 layers) — the new kernel

Primary hypothesis (single-gate gated depthwise short convolution), which matches
the LFM2.5 "double-gated" description only if a second gate exists — see variant
note below. All tensor names are candidates `[H]`; G0 replaces them (table in §9).

```
x_res = x
h     = RMSNorm(x, attn_norm)                                  [D]   ← same tensor
                                                                     name/role as in
                                                                     ATTN layers [H]
in    = h @ Win^T     -> [conv_in (C) | gate (C)]              [2C]  ← NEW proj,
        one fused tp_matmul call (exporter writes the tensor(s)       kernel K
        contiguously, §2 pattern); if GGUF stores ONE in_proj
        tensor [2C, D] this is a single tensor; if it stores
        separate in/gate tensors, exporter concatenates them
        into one contiguous [2C, D] block in that order.
y_c(t) = Σ_{j=0..Kc-1} Wconv[c, j] · conv_in_c(t - (Kc-1-j))  [C]   ← NEW primitive P1
        depthwise (channel c has its own Kc taps), causal:
        output at t depends only on inputs ≤ t; taps before t=0 read
        zero-initialised conv state. Tap ORDER (which end of Wconv is
        "now") is a G0/oracle question — see Gate G1.
z     = silu(y) ⊙ gate                                         [C]   ← reuse
        silu_mul_avx2(y, gate, C) exactly as the MLP does            (matmul.asm
        (transformer.asm:1387-1391 calls the same kernel).            exports it)
o     = z @ Wout^T                                             [D]   ← NEW proj,
x     = x_res + o
x     = x + MLP(x)   (identical shared MLP)
```

**Why this is cheap in this engine.** `transformer_forward` is token-at-a-time:
the caller loops positions and calls forward once per token, for prefill and
decode alike. There is no batched/chunked prefill path to teach about
convolution — the stateful ring buffer advances once per token by construction,
for every position, exactly as llama.cpp's decode does. (llama.cpp needs a
separate batched-prefill conv path; llmasm does not. This is the one place the
existing architecture is *simpler* than the reference.) The depthwise kernel
itself is `C·Kc ≈ 1024·3` multiply-adds per token — ~0.1% of one matmul — so a
correct scalar/AVX2 F32 loop is fine for v1; no quantised kernel is needed for the
conv taps (the tensor is expected F32 in GGUF `[H]`; the exporter copies it
verbatim like norm tensors).

**State handling.** `conv_state[conv_slot][c][0..Kc-2]` holds the previous
`Kc-1` values of `conv_in_c`, oldest first. Per token: compute `y` from state +
current `conv_in`, then shift and append current. **Reset:** when `pos == 0`,
zero the whole state buffer (one memset-style loop in `transformer_forward`
before the layer loop). This makes sequence restarts correct without any caller
or `model_init` cooperation, and gives Gate G5 (§8) an exact-equality test.
Note the arena is anonymous-mmap zero-filled at init, so first-run state is
already zero; the `pos==0` clear covers reuse within one process.

**"Double-gated" variant.** Local docs call these "10 double-gated convolution
blocks" (assessment §4). Two readings: (a) the block above *is* the double-gated
unit from Liquid's LFM1 lineage (gate on input + silu gate on output); (b) each
GGUF conv layer contains **two** gated-conv sub-blocks in sequence. G0 decides by
tensor inventory: if a conv layer carries two `in_proj`/`conv1d`/`out_proj`
triples (or a second gate tensor), the block diagram gains a second pass of
(P1 + gate + proj) and the exporter recipe/states double up. The patch sketch is
written for (a) with the (b) insertion point marked. Do not guess — G1's
single-layer oracle (§8) discriminates cheaply.

## 5. New primitives (complete list)

| # | Primitive | Shape / signature sketch | Reuse | Effort |
|---|---|---|---|---|
| P1 | Causal depthwise conv1d, stateful | `dw_conv1d(state[c][Kc-1], in[C], w[C*Kc], out[C], C, Kc)`; F32 weights, tap order `[TODO-G1]` | none — new kernel in `shared/transformer.asm` sketch (or new `shared/conv.asm`; see §7 note) | small (~40 asm lines scalar v1) |
| P2 | Gated activation | `silu_mul_avx2(conv_y, gate, C)` in place | **existing** `silu_mul_avx2` (MLP) | zero |
| P3 | Per-head output RMSNorm | loop `rmsnorm_avx2` over `n_heads` slices of `buf_att_out`, weight `[head_dim]` | **existing** `rmsnorm_avx2` + copy of QK-Norm loop pattern | tiny |
| P4 | (conditional) attention sigmoid gate | `A ⊙ sigmoid(h @ Wg^T)` slice-wise | new `sigmoid_mul` ~15 lines, only if G0 finds the tensor | tiny / zero |
| P5 | Conv projections | `Win [2C,D]`, `Wout [D,C]` via existing fused/single `tp_matmul_*` calls | **existing** dispatch (kind-aware tag slot, §6) | zero new kernels |

Everything else — embedding dequant, RMSNorm, RoPE, softmax, GQA attention,
SwiGLU MLP, residual adds, tied LM head — is reused byte-for-byte. Note `Win`'s
K=`D`=1024 and `Wout`'s K=`C`: if `C=D=1024`, both satisfy the v3 packed-kernel
K%256 gate. If G0 shows `C` is not a multiple of 256, the v3 path cannot run
`Wout` packed — fallback is the Q8_0 (v1/v2) export route for this arch, which
the sketch keeps open via the same dispatch helpers. `[TODO-G0]`

## 6. Format, loader, and loop generalisation

### 6.1 Header/kind-table additions (all append-only, old files unaffected)

- New flag bit **`HDR_FLAG_HYBRID = 32`** in `shared/constants.inc` (bits 1/2/4/8/16
  taken). File version stays `ASMBIN_VERSION_V3` (3); the flag selects the hybrid
  recipe. Files without the flag parse exactly as today.
- New header words in the reserved WS5-extension tail (bytes 156–255 are zero in
  every file written so far, `constants.inc:95-106`):
  `HDR_EXT_CONV_DIM` @156 u32, `HDR_EXT_CONV_KERNEL` @160 u32,
  `HDR_EXT_N_ATTN` @164 u32. (Names/values `[H]` pending G0 dims.)
- Kind table tail grows **only when the flag is set**: existing layout
  `[embed_tag][n_layers × u16 tag words]` followed by `[n_layers × u8 kind]`,
  kind ∈ {0=ATTN, 1=CONV}. Loader span check becomes `1+3L` bytes under the flag,
  `1+2L` otherwise (single conditional at `transformer.asm:368-373`).
- Tag-word slot reuse (7 slots, unchanged width): ATTN uses
  `(q,k,v,o,gate,up,down)` as today; CONV uses `(in, out, unused=0, unused=0,
  gate, up, down)` — i.e. slots 4–6 are the MLP in both kinds, so all MLP dispatch
  code is shared, and unused conv slots are skipped by every validation loop.
  Homogeneity gate (`transformer.asm:401-430` / WS2 loop 391–400) must become
  kind-aware: compare only used slots per kind. (WS2 `field==0 ⇒ embed tag`
  fallback continues to work for used slots. `[H]` — sketch marks this hunk.)
- `CTX_*` appends after `CTX_NL2` (offset 436), per the WS4/WS5 append-only
  convention — **not** inside the `CTX_BUF_*` block, because the reloc loop at
  `transformer.asm:721-728` hardcodes 20 contiguous buffer pointers starting at
  `CTX_BUF_X`. New fields: `CTX_HYBRID`, `CTX_CONV_DIM`, `CTX_CONV_KERNEL`,
  `CTX_N_ATTN`, `CTX_LAYER_KIND_PTR`, `CTX_BUF_CONV_IN`, `CTX_BUF_CONV_GATE`,
  `CTX_BUF_CONV_Y`, `CTX_CONV_STATE` (pointers relocated by a separate 4-iteration
  loop, or folded in by extending the count — sketch appends a second tiny loop to
  avoid touching the frozen 20). Buffers allocated only under the flag;
  `CONV_IN`/`CONV_GATE` allocated adjacently so the fused `[2C]` write is
  contiguous, like `buf_q/k/v` today (lines 634–644).

### 6.2 `model_init` changes

1. After the specials block (`transformer.asm:278-344`): if `HDR_FLAG_HYBRID`,
   require `file_size ≥ 256` (already the specials requirement — hybrid files
   always carry specials in v1), read the three ext words, validate:
   `conv_dim>0`, `1 ≤ conv_kernel ≤ 8`, `0 < n_attn ≤ n_layers`, kind-byte count
   of ATTN == `n_attn`, every kind byte ≤ 1. Store to new `CTX_*`.
2. Kind-aware homogeneity + min-payload checks: the current minimum-one-layer
   computation (lines 545–589) assumes an attention payload. Under the flag,
   compute both attn-min and conv-min payloads and require stride ≥ max(both).
3. Arena: after the KV caches (lines 694–707), allocate conv buffers + state;
   KV cache size uses `n_attn` instead of `n_layers` under the flag (one
   conditional where `CTX_N_LAYERS` is loaded, line 695).
4. Everything else (dims, vocab, EOS/specials, strides, tokenizer spans) is
   architecture-generic already and needs no change. QK-Norm flag will be clear
   for LFM2, so §3c stays skipped by the existing gate.

### 6.3 Layer loop changes (`transformer_forward`)

- Frame grows 136 → 152 bytes (still 16 B-aligned: 48 pushes + 152 + 8 ret = 208)
  to add locals: `attn_slot`, `conv_slot`, `p_out_norm`, `p_conv_w`. (Free space
  in the current frame is only 8 bytes.)
- At `.layer_lp`, after computing the layer base pointer, load kind byte
  `l` (0 when not hybrid). Norm walk is common: `in_norm` at base; then
  ATTN+hybrid: `attn_out_norm` (`[head_dim]`), `ffn_norm`; CONV: `ffn_norm`
  directly (plus, under reading (b) of §4, an optional second norm — G0).
- Recipe walk branches: ATTN = existing walk; CONV = `p_in_proj, p_out_proj`
  (stack slots `[rsp+56]/[rsp+64]` reused), `conv1d` F32 tensor pointer
  (`[rsp+136]`), then shared gate/up/down slots. `ALIGN64`-between-tensors
  convention is kept everywhere.
- Dispatch: `kind==CONV → .conv_block` else existing attention sequence.
  `.conv_block` = rmsnorm → fused in_proj → P1 → `silu_mul_avx2` → out_proj →
  `vec_add` residual → **fall into the MLP sequence** (labelled `.mlp_entry` at
  current line 1353). Attention path gets two insertions: P3 loop between
  `.att_done` and §3g, and `attn_slot` increment after §3f; the KV-store base
  (line 1141) switches from `l` to `attn_slot`. `conv_slot` increments in the
  conv branch only.
- `pos==0` conv-state clear before the layer loop (§4).

## 7. Exporter changes (`scripts/export_gguf.py`; `export_weights.py` out of scope)

The GGUF exporter is the only export path in scope (the safetensors exporter
`export_weights.py` would need the HF checkpoint; not required for WS20/21).

1. **Arch prefix:** extend line 230: `_p = "lfm2" if "lfm2.embedding_length" in g.kv
   else ("qwen3" if … else "llama")`. Read dims from `lfm2.*` kv exactly as the
   existing code reads `qwen3.*/llama.*`; `head_dim` fallback `dim // n_heads`
   already exists (line 236). `rope_theta`/`rms_eps` keys: confirm names at G0
   (the generic reads at lines 238–239 may need an lfm2-specific key spelling).
2. **Layer-kind probe (new):** for each `l`, kind=ATTN iff `blk.{l}.attn_q.weight`
   exists, CONV iff the conv input-projection tensor name (G0) exists. Assert
   exactly one of the two per layer; record counts (expect 10/6, warn otherwise).
   This probe — not a hardcoded pattern — writes the kind bytes.
3. **Recipes:** replace the single `LAYER_MATS` (lines 256–264) with per-kind lists:
   `ATTN_MATS` = today's list; `CONV_MATS` = in-proj, out-proj, ffn gate/up/down
   (names `[H]` §9). Norm specs per kind (lines 317–323 pattern): ATTN layers add
   `attn_out_norm [head_dim]` `[H]`; CONV layers add none (plus variant (b) item
   if G0 finds it). The F32 `conv1d` tensor is copied verbatim after the proj
   matrices and is **exempt from tag words and homogeneity** (it is not a matmul).
4. **Quantisation:** conv proj matrices go through the existing
   `copy_tensor_maybe_requant` path, so `--requantize-q4k` covers them if the
   GGUF mixes Q4_K/Q6_K (likely for Q4_K_M `[H]` — G0 reports the type census).
   The fused-call contiguity the engine relies on is the *exporter's* to create:
   write tensors in recipe order (the .asmbin is a private format; GGUF writer
   order is irrelevant — cf. the ws6 probe flags about GGUF non-contiguity, which
   do not apply here).
5. **Stride:** compute per-kind payload; uniform stride = max, pad smaller layers
   (replaces the assert at lines 359–360 with per-kind stride bookkeeping; write
   loop branches on kind).
6. **Kind table + header:** append kind bytes after the layer words; set
   `FLAG_HYBRID(32)`; patch conv_dim/kernel/n_attn into header bytes 156/160/164
   using the existing byte-patch pattern (lines 389–390). `--allow-mixed` semantics
   unchanged.
7. **Tokenizer:** `--tokenizer-json` already exists; feed it the LFM2 tokenizer.json
   from the HF repo (vocab 65,536). `build_tokenizer_blob` is arch-generic. EOS/
   specials come from GGUF kv via `ew.resolve_specials_gguf` as today — G0 must
   confirm the ids it resolves for lfm2 (chat markers `<|im_start|>` etc. `[H]`).

## 8. Gate plan (artifact → oracle → tolerance)

All gates are pass/fail before moving on; tolerances follow repo precedent
(requant corr ≈ 0.997 baseline in `export_gguf.py` header; f32-activation v3
kernels are near-exact vs llama.cpp modulo summation order).

| Gate | Artifact | Oracle | Pass condition |
|---|---|---|---|
| **G0 probe** (blocks everything) | `docs/cpu-inference/data/ws20-lfm2-probe.json` via `gguf_import` dump of both local GGUFs | the GGUFs themselves | kv dims (`lfm2.*`), per-layer tensor names/shapes/types, kind per layer (expect 10 CONV + 6 ATTN), conv kernel size/dim, presence of `attn_out_norm`/gate/second-conv tensors, quant-type census, tokenizer/EOS kv. **Until G0 lands, §3–§7 names marked `[H]` must not be coded.** |
| **G1 conv kernel unit** | harness calling P1 standalone (test asm or Python-driven .asmbin run with a 1-conv-layer stub) | NumPy reference implementing §4 with tap order A; if mismatch, tap order B (reversed) — one of them must match to ≤1e-6 rel err on random inputs, incl. state across 3 sequential tokens and zero-state start | exact-ish (f32, same op order class): max rel err < 1e-5; always-on `pos==0` reset verified |
| **G2 exporter round-trip** | `models/lfm2.5-350m-q4k.asmbin` | `gguf_import.tensor_f32` dequant of every exported matrix | per-tensor corr ≥ 0.997 (requant) or exact byte equality (verbatim path); norm/conv1d tensors byte-equal; loader `model_init` accepts, rejects truncated/corrupt variants (existing negative tests still pass) |
| **G3 one-layer / one-token logits** | engine run, fixed prompt, `compute_logits` on last token | llama.cpp on the same GGUF (same prompt/template), top-5 logits | argmax match; logits cos-sim ≥ 0.999 across vocab; catches recipe/order/gate errors |
| **G4 greedy decode** | 32 greedy tokens from a fixed prompt (use the assessment's battery prompts) | llama.cpp greedy, same prompt | ≥ 30/32 exact token matches (allow summation-order flips only); report first divergence index regardless |
| **G5 prefill≡decode** | same prompt run token-by-token (positions 0..n) vs fresh process | itself | byte-identical logits at every position (conv-state determinism; exact, no tolerance) |
| **G6 perf sanity** | bench script (existing harness) | llama.cpp numbers in assessment (44.96 tg / 127.33 pp tok/s, 4 threads) | report only; expect decode ≥ llama.cpp if conv cost stays ~0 (it should — P1 is tiny) |

Regression gate (continuous): Qwen3-0.6B q4k + SmolLM2 artifacts must still load
and produce identical logits to pre-change builds (flag-clear paths untouched).

## 9. Candidate GGUF tensor names `[H]` — to be replaced by G0 output

Best-guess llama.cpp-canonical names for arch `lfm2` blocks; the exporter will
hold them in **one constants block** so G0 corrections are a 10-line edit.
Confidence is low-to-medium throughout — this table is a probe checklist, not a spec.

| Role | Candidate GGUF name | Alt candidates | Confidence driver |
|---|---|---|---|
| pre-attn/pre-conv norm | `blk.{l}.attn_norm.weight` | `blk.{l}.ssm_norm.weight` (conv layers) | llama.cpp lfm2 reuses attn/SSM norm slots |
| attn Q/K/V/O | `blk.{l}.attn_q/k/v/output.weight` | — | standard |
| per-head out norm | `blk.{l}.attn_out_norm.weight` `[head_dim]` | `blk.{l}.attn_output_norm.weight` | brief + plan say "per-head output norms" |
| conv in-proj | `blk.{l}.ssm_in.weight` | `blk.{l}.conv_in.weight`, `blk.{l}.ssm_in_proj.weight` | llama.cpp SSM naming |
| conv gate proj (if separate) | `blk.{l}.ssm_gate.weight` | fused into `ssm_in` `[2C]` | §4 split question |
| conv taps | `blk.{l}.ssm_conv1d.weight` `[Kc, C]` (ggml order) | `blk.{l}.conv1d.weight` | depthwise F32 expected |
| conv out-proj | `blk.{l}.ssm_out.weight` | `blk.{l}.conv_out.weight` | |
| FFN | `blk.{l}.ffn_norm/gate/up/down.weight` | — | standard, shared by both kinds |

## 10. Risks and open questions

1. **G0 dependency (highest).** Every LFM2-specific name/dim above is a hypothesis
   because the ws6 probe JSON has no LFM2 entry and web was unavailable. Mitigation
   is built into the plan: G0 is a pure dump of local files already on disk; no
   design element above survives contact with G0 unchanged except the architecture
   (kind table, slot compaction, shared MLP, token-at-a-time conv state), which is
   name-independent.
2. **Tap order / causal padding convention** for P1 (which tap is "now", zero vs
   replicate pad at t<Kc). Wrong choice still produces plausible text — G1's
   two-hypothesis oracle is mandatory, not optional.
3. **Double-gated reading (b)** — if each conv layer stacks two gated-conv
   sub-blocks, recipe/state sizes double; bounded extra work, same primitives.
4. **Attention gating (P4)** may or may not exist in the 350M GGUFs.
5. **Quant census:** if conv proj matrices in the GGUF are Q6_K (or mixed), the
   homogeneous-v3 rule forces `--requantize-q4k` — already supported, but G2's
   corr gate must pass on the new tensors too. If a K dimension is not %256, v3
   packed path is impossible for that tensor → Q8_0 export route for lfm2 (v1/v2
   files exist in this repo's history pattern) or a general-K kernel — larger
   decision, escalate at G0.
6. **Tokenizer source:** needs the HF `tokenizer.json` for LFM2.5-350M; confirm it
   matches the GGUF vocab/merges at G0/G2 (token count assertion).
7. **Licence `lfm1.0`** covers the weights; fine for local research use, check
   before publishing artifacts.
8. **Speed expectation:** conv layers replace 3 matmuls (QKV) with 2 (in/out)
   plus a negligible kernel, and 10/16 layers skip attention entirely — decode
   should meet or beat llama.cpp's 44.96 tok/s at 4 threads (G6, report-only).

## 11. Landing order (for the implementing workstream)

G0 probe → exporter arch branch (G2) → constants/header + loader parse (§6.1–6.2,
flag-gated, regression-checked) → P1+P3 kernels (G1) → loop branch (§6.3) →
G3/G4 vs llama.cpp → G5/G6. WS20 (kernels) and WS21 (arch id + exporter) from
`engine-extension-plan.md` collapse into this single sequence; the patch sketch
assumes it.
