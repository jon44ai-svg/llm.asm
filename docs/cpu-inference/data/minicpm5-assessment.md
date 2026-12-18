# MiniCPM5-1B in llm.asm: what would it take? (WS24 investigation)

Question: what would it take to run MiniCPM5-1B (`models/gguf/MiniCPM5-1B-Q4_K_M.gguf`,
657M, present locally) natively in llm.asm's CPU engine?

Method: read-only. Sources are the repo docs/code read in this session plus one
HF `config.json`/`tokenizer_config.json` fetch via the repo's hf-analysis tool
(2026-12-12). Every claim below is tagged **[S]** (sourced, with the source) or
**[U]** (unknown — needs the probe named in §5). No GGUF bytes were parsed and
no engine code was run for this report.

**Headline:** MiniCPM5-1B is a plain dense Llama-architecture transformer
whose dimensions pass every loader gate this engine has. The one real blocker
is that it is **untied** (`tie_word_embeddings=false`): the engine's LM head
unconditionally reuses the embedding matrix, and neither exporter writes a
separate `lm_head`/`output.weight`. Everything else is either already handled
(no-QK-norm path, WS4) or a probe away. **Conditional GO** (§5).

---

## 1. Arch summary (sourced vs unknown)

| Fact | Value | Source |
|---|---|---|
| Architecture class | `LlamaForCausalLM` (HF) / `llama` (GGUF) | [S] `sources.md:123`; `choosing-cpu-models.md:246` |
| Layers | 24 | [S] `sources.md:123`; HF config fetch |
| Hidden size (`dim`) | 1536 | [S] `sources.md:123`; HF config fetch |
| Intermediate size (`hidden`) | 4608 | [S] HF config fetch (not in repo docs) |
| Heads Q/KV | 16 / 2 (GQA ratio 8) | [S] `sources.md:123`; HF config fetch |
| `head_dim` | 128 (explicit in config; note `dim/heads` = 96 ≠ 128) | [S] `sources.md:123`; HF config fetch |
| Vocab | 130560 | [S] `sources.md:123`; HF config fetch |
| Context (config) | 131072 | [S] `sources.md:123`; HF config fetch |
| RMS eps | 1e-6 | [S] HF config fetch |
| RoPE theta | 5,000,000 | [S] HF config fetch |
| Tied embeddings | **false** | [S] HF config fetch |
| EOS (generation) | `[1, 130073]`; `eos_token="</s>"`, `bos_token="<s>"` | [S] HF config fetch (tool-sourced ids; re-probe in §5) |
| Chat specials | `<\|im_start\|>`=130072, `<\|im_end\|>`=130073, `<think>`=8, `</think>`=9 | [S] HF config fetch |
| Local GGUF | `MiniCPM5-1B-Q4_K_M.gguf`, 688,065,920 B (0.688 GB) | [S] `sources.md:123`; `cleanup-candidates.md:46`; file present in `models/gguf/` |
| llama.cpp speed (Q4_K_M, 4T, this machine) | 25.77 decode / 55.09 prefill tok/s | [S] `choosing-cpu-models.md:262`; `lfm2-350m-assessment.md:108` |
| Params | 1.08B total | [S] `choosing-cpu-models.md:246` |

**Does the WS6 probe cover MiniCPM5? No.** [S] `ws6-gguf-layout-probe.json`
contains exactly two entries, both Qwen3-0.6B
(`Qwen3-0.6B-Q4_K_M.gguf`, `Qwen3-0.6B-Q8_0.gguf`); the support matrix says the
same explicitly (`model-support-matrix.md:44`: "the probe file contains only
the 0.6B GGUFs"). The matrix row for MiniCPM5-1B currently asserts no blocker
because nothing was investigated (`model-support-matrix.md:43`). This report
fills that gap from the HF side; the GGUF side is §5's probe.

**Unknowns [U]** (all decidable by one probe run, §5):

- GGUF metadata keys: `llama.rope.freq_base`, `llama.rope.dimension_count`,
  `llama.rope.scaling.*`, `llama.attention.scale`, context length as converted.
- GGUF tensor inventory: presence of `output.weight` (expected if untied —
  **[U]**, must confirm, not assumed), absence of `blk.*.attn_q_norm.weight` /
  `attn_k_norm.weight` (expected for `llama` arch — **[U]**), per-tensor types
  (Q4_K_M naming implies a Q4_K/Q6_K mix like Qwen3's — **[U]** until probed).
- Tokenizer type in GGUF (`tokenizer.ggml.model`) and in HF `tokenizer.json`
  (byte-level BPE or not). The engine's tokenizer blob assumes GPT-2-style
  byte BPE (`export_weights.py:125-148`); WS4 already had to patch missing
  single-byte pieces for SmolLM2, so this is a real check, not a formality.
- Any MiniCPM-specific scale fields (see §2.6).

## 2. Delta vs the current engine

Engine baseline (read in `shared/transformer.asm`, `shared/constants.inc`,
`scripts/export_weights.py`, `scripts/export_gguf.py`, `scripts/verify_ref.py`):
pre-norm dense block `RMSNorm → Q/K/V → [optional per-head QK-Norm] →
split-half NeoX RoPE → GQA → O + residual → RMSNorm → SwiGLU (SiLU gate×up) →
down + residual`, final RMSNorm, **tied** LM head; header v1/v2 (Q8_0 split
rows) or v3 (homogeneous packed Q4_K/Q6_K, fixed layer stride); WS4 no-QK-norm
branch gated by `HDR_FLAG_QK_NORM`; WS5 specials from header extension.

### 2.1 Tensor names — match, except the LM head (BLOCKER)

HF names are the standard Llama set the exporter already expects:
`model.embed_tokens.weight`, `model.layers.{l}.input_layernorm`,
`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`,
`post_attention_layernorm`, `model.norm` (`export_weights.py:437-499`) [S].
GGUF names are the standard `blk.{l}.attn_*`/`ffn_*` set (`export_gguf.py:256-264`),
and the arch-prefix probe already falls back to `llama` when
`qwen3.embedding_length` is absent (`export_gguf.py:230`) [S].

The exception is the output projection. MiniCPM5-1B is untied [S], so it has a
separate `lm_head.weight` (HF) / `output.weight` (GGUF) of shape
`[130560, 1536]` = 200.5M params **[U: shape — inferred from vocab×dim; probe
confirms]**. Today:

- `export_weights.py:439-444` verifies `embed == lm_head` only when tied; when
  untied it silently ignores `lm_head.weight` and never writes it. It would
  emit a loadable-but-wrong artifact.
- `export_gguf.py:373` hardcodes `FLAG_TIED_EMB`, flatten-copies only
  `token_embd.weight` + `output_norm.weight`, and never touches `output.weight`.
- The loader never populates `CTX_LM_HEAD_PTR` (`constants.inc:157` exists;
  `ws4-patch-map.md:420-421` records "loader still assumes tied
  unconditionally"); the logits matmul reads `CTX_EMB_PTR`
  (`transformer.asm:1438`, "; tied embeddings!"). `verify_ref.py:304` likewise
  projects with the embedding.

This is also the flagged gap in `llmasm-extension-plan.md:29` ("blocks untied
models generally"). **Cost of the fix is not just code:** the untied head adds
~209 MB (Q8_0) or ~118 MB (Q4_K) to the artifact, and in v3 the natural home
for an lm-head offset, `HDR_OFF_LM_HEAD` (bytes 112–119), is already reused as
the kind-table offset (`constants.inc:77-93`) — an untied v3 file needs a new
offset slot (e.g. the reserved specials bytes at 152+, or a flag-gated fixed
position after the layers) and a flag-bit design decision. The v2/Q8_0 path
has no such collision.

### 2.2 Norms / QK-norm — already handled (WS4), pending probe

Pre-norm RMSNorm placement (input, post-attention, final) matches the engine
exactly [S: `transformer.asm:4-9` header]. Llama-arch checkpoints have no
`q_norm`/`k_norm` tensors; both exporters tensor-probe layer 0 and auto-clear
`FLAG_QK_NORM` (`export_weights.py:414-422`, `export_gguf.py:240-245`), and the
loader recipe + S3c gate branch on that flag (proven end-to-end for SmolLM2 by
the WS4 gate: `--raw` max_abs 3.03e-05, cos 1.000000000 vs the no-QK oracle,
`ws4-gate-report.md:51`) [S]. MiniCPM5 presence/absence is still **[U]** until
the tensor probe runs — but whichever way it lands, no new norm code is needed.
The v3 min-pair/stride checks already account for the flag
(`transformer.asm:548-552`).

### 2.3 Attention — shapes pass; scale and RoPE flavour need the probe

- Geometry [S: derived from §1 config]: `q_dim = 16×128 = 2048`,
  `kv_dim = 2×128 = 256`, GQA ratio 8. Loader gates: heads multiple of kv
  heads (`transformer.asm:223-230`) ✓; `dim/hidden/q_dim/head_dim` nonzero
  multiples of 32 and ≤ `Q8_MAX_K=16384` (`:186-244`) ✓ (1536/4608/2048/128);
  v3 pack gate needs multiples of 256 (`:354-362`) ✓ — unlike SmolLM2
  (dim 960, blocked), MiniCPM5 passes the packed path on geometry alone.
  Explicit `head_dim=128` (≠ dim/heads=96) is fine: the HF exporter reads
  `cfg["head_dim"]` when present (`export_weights.py:391-395`) and the GGUF
  exporter reads `llama.attention.key_length` (`export_gguf.py:236`) [S].
- Attention scale: the engine hardcodes `1/sqrt(head_dim)`
  (`transformer.asm:847-853`; oracle `verify_ref.py:258`), and there is no
  header slot for a custom scale. The HF config fetch shows no scale field
  **[U: the tool prints a field subset — absence is not proof]**; the GGUF key
  `llama.attention.scale` is unprobed **[U]**. If a non-default scale exists,
  this becomes a header-field change, not a tweak.
- RoPE: theta 5e6 is carried in the header (`HDR_ROPE_THETA`) and
  `init_rope_freqs` is generic (`math.asm:252-288`) [S]. The kernel implements
  **split-half (NeoX) rotation only** (`math.asm:337-371`; oracle
  `verify_ref.py:273-277`) [S]. Standard Llama uses the same half-split
  rotation in HF, so this is *expected* to match — but GGUF conversion may
  permute Q/K rows (llama.cpp's llama arch historically stores weights
  permuted for its RoPE convention), and `llama.rope.dimension_count` /
  `llama.rope.scaling.*` are unprobed **[U]**. The decider is numeric: the
  WS4-style `--raw` gate against the oracle (§4d). If permutation handling is
  needed, it most likely lands in the exporter (de-permute on write), not the
  kernel — but that is a guess until probed **[U]**.

### 2.4 FFN / activation — match

SwiGLU with `silu(gate) * up` (`transformer.asm:1387-1391`, oracle
`verify_ref.py:238-244,294-299`) is the standard Llama MLP the engine already
implements [S]. `intermediate_size=4608` [S] flows through the same
gate/up/down shapes. No GLU variant, no activation change indicated **[U only
insofar as no raw config.json was read in full — see §5]**.

### 2.5 Quantisation paths — both open on geometry; GGUF types unprobed

- **v2 Q8_0 (HF safetensors):** shape-legal everywhere. Blocker is logistics:
  the BF16 checkpoint is ~2.2 GB to download, and WS4 measured only 2.41 GB
  free on C: before its (smaller) download (`ws4-gate-report.md:22`) [S] —
  disk-gated, possibly infeasible without cleanup.
- **v3 packed (GGUF):** geometry passes (§2.3). The local file is Q4_K_M,
  which for Qwen3 meant a mixed Q4_K/Q6_K inventory that the homogeneous v3
  gate rejects (`transformer.asm:401-430`); the exporter's `--requantize-q4k`
  mode already handles that by requantizing Q6_K→Q4_K
  (`export_gguf.py:18-29,124-141`) [S]. Whether MiniCPM5's file is mixed, and
  which tensors carry which type, is **[U]** until probed. Note the WS26
  mixed-kind design (`data/ws26-mixed-kind-design.md`) would let a future
  exporter skip requantization, but it is design-only today.

### 2.6 "MiniCPM scale quirks" — no sourced evidence; do not assert

The brief asks about MiniCPM's historically depth-scaled residual branches.
**Repo evidence: none.** A full-repo search for `scale_depth`, depth-scaling,
or softcap terms found no MiniCPM-related hits, and none of
`choosing-cpu-models.md`, `sources.md`, `lfm2-350m-assessment.md`, or the
support matrix mentions any scale convention for this model. The extension
plan's one-liner — "arch not implemented (dims/scale conventions differ)"
(`engine-extension-plan.md:14`) — is an unsourced prior, and its "dims differ"
half is demonstrably wrong (§2.3: every dim passes). The HF config fields
returned show a conventional Llama config with no scaling field **[U: subset
fetch]**. Verdict: treat depth-scaled residuals as **unverified folklore for
this checkpoint** until the raw `config.json` and GGUF kv are dumped (§5).
If a `scale_depth`-like field existed, it would mean per-layer residual
multipliers in exporter + kernel + oracle — a phase-(c) change — which is
exactly why the probe comes before any effort commitment beyond §4a.

### 2.7 Tokenizer / specials / chat — mostly ready, two checks

WS5 specials resolution needs `<|im_start|>`/`<|im_end|>` resolvable from the
tokenizer files (`export_weights.py:296-311`) or GGUF token list
(`export_weights.py:347-376`); both exist for MiniCPM5 (130072/130073) [S].
`<think>`/`</think>` (8/9) exist [S], so the think-pair slot validates.
EOS `[1, 130073]` [S] fits the two-slot header. Remaining **[U]**: (i) NL/NL2
byte-piece tokens must exist in the vocab (resolver fails loud otherwise —
cheap to test); (ii) byte-BPE assumption (§1); (iii) the engine's minimal
chat template (`verify_ref.py:198-210`) vs MiniCPM5's trained template —
irrelevant for the `--raw` correctness gate, relevant for chat quality.

### 2.8 Fit on this machine

Q8_0 artifact ≈ embed 200 MB + lm_head 209 MB + 24 layers × ~50 MB ≈ 1.6 GB;
KV cache @4096 ≈ 192 MiB (`24×2×128×4096×4B×2`). Fits the 6 GiB budget
comfortably [S: arithmetic from §1 dims; cf. `choosing-cpu-models.md:56-79`].
Expected native decode: llama.cpp Q4_K_M measured 25.77 tok/s [S]; a native
Q8_0 build would land below that, a requantized-Q4_K v3 build above the
engine's current Q4_K numbers — not estimated further here.

## 3. What the change set looks like

1. **Exporter (both paths):** write the untied LM head
   (`lm_head.weight` → new section; `output.weight` → same), clear
   `FLAG_TIED_EMB`, fail loud if a tied-required consumer sees it otherwise.
   GGUF path additionally: probe `output.weight` presence and refuse
   (not silently skip) when untied-but-absent. HF path: remove the
   tied-only verify branch's silent skip (`export_weights.py:439`).
2. **Format:** one flag bit / offset slot for the lm-head section that does
   not collide with v3's kind-table reuse of bytes 112–119 (§2.1). WS2/WS5
   precedent is additive-in-v3 behind a flag (`ws26-mixed-kind-design.md:15,43-49`).
3. **Loader/kernel:** populate `CTX_LM_HEAD_PTR` when the flag is set and
   dispatch the logits matmul (v2 `tp_matmul_q8_0` / v3 `tp_matmul_kquant`
   with the head's own tag) on it instead of `CTX_EMB_PTR`
   (`transformer.asm:1438-1451`). No new matmul kernels. RoPE/scale changes
   only if the probe forces them (§2.3).
4. **Oracle:** `verify_ref.py` untied branch (load separate head; `_load_weights`
   `verify_ref.py:123-165`, logits `:304`). Note the pre-existing v3 oracle
   gap (`ws26-mixed-kind-design.md:34`): v3 files can't be oracle-verified
   today, so the first gate should use the v2/Q8_0 artifact unless the v3
   oracle lands first.
5. **Gate:** WS4-shaped: export → `--raw` prefill logits vs oracle
   (FAST_Q8=0 exact + FAST_Q8=1 production) → chat smoke → Qwen3+SmolLM2
   regression. The WS4 numbers are the pass template (`ws4-gate-report.md:47-54`).

## 4. Effort (program Bayesian terms)

Priors from `progress/dashboard-format.md:63-75`: kernel/asm phases
μ₀=0.35, σ₀=0.55 (≈1.4× expected overrun, wide); docs/probe/script μ₀=0.15,
σ₀=0.45. Predictive p90 = p50 · exp(μ + 1.28·√(σ² + σ₀²/(n+1))). Program
actuals so far include a 3.3× probe overrun from oracle mismatch
(`setbacks-log.md:104-106`, WS3: p50 45 → actual 149), which is why the
gate phase below is not estimated optimistically. Estimates are per phase,
as if dispatched fresh today:

| Phase | Class | p50 | p90 | Basis |
|---|---|---|---|---|
| (a) Investigation-complete: run WS6-style prober on the local GGUF (kv keys, tensor inventory/types, `output.weight`, q/k-norm presence, homogeneity), dump raw HF `config.json`, check tokenizer type + NL/NL2 pieces | probe | **25 min** | **55 min** | Prober exists (WS6 ran 45/80 as a *build-the-prober* phase); here it is re-run + read. p90 covers a surprise field (scale/rope_scaling) needing follow-up reads |
| (b) Exporter support: untied lm_head in `export_weights.py` + `export_gguf.py`, format slot/flag, `verify_ref.py` untied branch | script | **50 min** | **110 min** | Mechanical but three files must agree byte-for-byte; WS5 specials work is the template. Oracle-mismatch is the overrun mode |
| (c) Loader/kernel: `CTX_LM_HEAD_PTR` populate + flag-gated logits dispatch (+minpay/span checks); RoPE de-permute *only if* probe requires it (exporter-side) | kernel | **60 min** | **145 min** | Small asm, but header-layout decisions in v3 (§2.1) are the risk; if an interleaved-RoPE kernel were needed this roughly doubles — probe decides |
| (d) Gate verification: v2 artifact `--raw` logits vs oracle (both FAST_Q8 modes), chat smoke on EOS 1/130073, Qwen3/SmolLM2 regression, dated report | bench/kernel | **45 min** | **105 min** | WS4 gate is the template; WS3's 3.3× oracle-mismatch actual argues for the wide p90 |

Sequential total: p50 ≈ **180 min**; summing p90s (≈415) overstates the
combined pessimistic case — a defensible combined p90 is ≈ **300 min**
(correlated risk is concentrated in (a)'s probe outcome: a clean probe
collapses (b)+(c) toward their p50s; a dirty one blows up (c)).

**Dominant uncertainty:** the unprobed GGUF/HF facts in §1 — specifically
whether `output.weight` exists as expected, whether any rope-scaling or
attention-scale key is present, the Q4_K_M tensor-type mix, and the
tokenizer's BPE flavour. All four are `missing-input`-class unknowns
(`dashboard-format.md:81-83`) that a single 25-minute probe retires. The
second-order uncertainty is the v3 lm-head offset placement (§2.1), which
is a design decision, not a discovery.

## 5. Recommendation: conditional GO

**Conditional GO**, conditioned on the §4(a) probe showing: (i)
`output.weight` present (or HF `lm_head.weight` shapes as expected),
(ii) no non-default attention scale / rope-scaling / depth-scale field,
(iii) split-half-compatible RoPE (or an exporter-side de-permutation),
(iv) byte-BPE tokenizer with NL piece present. Any single failure flips
the relevant phase to its p90+ and should re-trigger a GO/NO-GO review —
in particular a depth-scale field would make this a NO-GO until scoped
as its own design (it touches kernel, oracle, and both exporters).

**Smallest next step (do this first, ~25 min, read-only):** re-run the WS6
GGUF layout prober against `models/gguf/MiniCPM5-1B-Q4_K_M.gguf` and dump
its full kv dict + tensor table, plus fetch the raw
`openbmb/MiniCPM5-1B/config.json`. That one artifact answers every [U] in
§1–§2 except the tokenizer/measure checks, and converts §4 from priors to
a committed estimate. Prefer the GGUF path for the build itself (file is
local; the HF BF16 download is disk-gated at ~2.4 GB free) with
`--requantize-q4k` for v3 homogeneity, gated first via a v2/Q8_0 export
only if the oracle gap (§3.4) blocks v3 verification.

Until then: **do not** run either exporter naively on this model — both
would emit a silently wrong (tied-head) artifact (§2.1).
