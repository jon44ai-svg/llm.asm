# Extending `llmasm` to useful models — plan, export timings, bottlenecks

Written 2026-12-11 per user request (see `requests-log.md`). This is a plan,
not yet implemented engine code: the asm changes are surgical but touch the
hot path, so they should land one model at a time with the Python oracle
(`scripts/verify_ref.py`) as the gate.

> Execution context: this plan is carried out workstream-by-workstream under the approved 2026-12-12 coordinator plan (10 workstreams WS1–WS10; WS4/WS5 own §1–§3 here).

## 0. What `.asmbin` creation took (recorded)

| Model | Export command time | Artifact | Source |
|---|---:|---:|---|
| Qwen3-1.7B Q8_0 (fp16 scales) | **113.66 s** | 1,838,448,832 B (layer stride 53,494,784 B) | `data/qwen3-1.7b-native.md` |
| Qwen3-0.6B Q8_0 | not separately timed this session | 643,469,504 B | shipped artifact; do not invent a number |

Export is a **one-off, offline cost** (Python + numpy quantize, ~2 min for 1.7B).
It is not on the inference path. The loader `mmap`s the artifact read-only, so
"creation time" never affects tok/s. What *does* affect tok/s is artifact size:
1.7B Q8_0 is 2.86× the 0.6B bytes and runs 3.59× slower (memory pressure).

## 1. Where the Qwen3-only assumptions live (verified in source)

| # | Assumption | Location | Effect on other models |
|---|---|---|---|
| A | Layer layout is a **fixed 11-pointer recipe**: `dep_in_norm, q_norm, k_norm, post_norm` then 7 projections at computed offsets, **every layer advances by the same `layer_stride`** | `shared/transformer.asm` lines 680–743 (`.layer_lp`) | Models without `q_norm`/`k_norm` (Llama, Qwen2, SmolLM2) have a different per-layer byte layout → **wrong pointers, garbage**. This is blocker #1. |
| B | QK-Norm step (§3c) is **unconditional**: per-head RMSNorm over `head_dim` using `q_norm`/`k_norm` pointers | `transformer.asm` lines 763–796 | Even if pointers were fixed, this step would corrupt Q/K for no-QK-norm models. Needs a flag-gated skip. |
| C | **Header flag `HDR_FLAG_QK_NORM` (2) is written by the exporter but never read by the loader** | `scripts/export_weights.py` line 327 sets it; `grep HDR_FLAGS shared/` only tests `HDR_FLAG_FP16_SCALES` | The format already anticipated this branch; the engine just never implemented it. Good news: no format break needed. |
| D | **Tied embeddings**: lm_head projection uses `CTX_EMB_PTR` unconditionally | `transformer.asm` line 1061 (`; tied embeddings!`); `CTX_LM_HEAD_PTR` exists in the struct (offset 72) but the loader **never populates it** (no `HDR_OFF_LM_HEAD` read) | Models with `tie_word_embeddings=false` would need a separate lm_head section. Both target candidates below are tied=true, so this is **not** a blocker for them — but it blocks untied models generally. |
| E | **Chat template hardcodes Qwen3 token IDs**: `TOK_IM_START 151644`, `TOK_IM_END 151645`, `TOK_THINK_START 151667`, `TOK_THINK_END 151668`, `TOK_USER 872`, `TOK_ASSISTANT 77091` | `shared/constants.inc` lines 87–96; `shared/tokenizer.asm` `tok_build_chat_prompt` | Qwen2.5-0.5B shares these IDs exactly (verified via MCP). SmolLM2 uses **1/2** as im_start/im_end → its chat mode would emit wrong tokens. `--raw` mode bypasses the template entirely. |
| F | **EOS stops generation on two hardcoded IDs** from the header (`CTX_EOS_1/2`) | `01-qwen3-inference/main.asm` lines 636–639; exporter writes 151645/151643 | Exporter must write per-model EOS (SmolLM2: 2; Qwen2.5: 151645). Header already carries both fields — exporter change only. |
| G | **Tokenizer**: GPT-2-style BPE with byte-level map + Fibonacci merge hash table, vocab arrays sized by header `vocab_size` | `shared/tokenizer.asm`; `export_weights.py` `build_tokenizer_blob` | Generic over vocab *if* tokenizer.json is GPT-2 BPE. SmolLM2 (49,152 vocab) and Qwen2.5 (151,936) both qualify. LFM/Gemma use different tokenizers → out of scope. |
| H | **Shape gates in loader**: `dim`, `hidden_dim`, `head_dim`, `q_dim` must be nonzero multiples of 32 and ≤ `Q8_MAX_K`=16384; `n_heads % n_kv_heads == 0` | `transformer.asm` lines 158–218 | Both candidates pass (see §2). Note the loader *does* validate these now — the `safety_assessment_plan.md` BSS-smash concern is addressed in this code path. |

Everything else in the forward pass is already generic: RoPE (split-half,
`compute_rope_cs` from header theta/head_dim), fused QKV and gate+up matmuls
(`tp_matmul_q8_0`), GQA attention with head-major KV cache (`FAST_Q8` path),
SwiGLU MLP, residual adds. **No kernel changes are needed for Llama-family
dense models** — only layout/flag/template branches.

## 2. Candidate models, in priority order (from MCP analysis, 2026-12-11)

| Priority | Model | Arch | Shapes | Specials vs Qwen3 | llmasm work needed |
|---|---|---|---|---|---|
| 1 (user-facing) | **SmolLM2-360M-Instruct** | `LlamaForCausalLM` | hidden 960, interm 2560, 32L, 15/5 heads, head_dim **64 derived**, vocab 49152, tied=true | **different** (im_start/im_end = 1/2, eos `<\|im_end\|>` gen 2) | Layout branch (A+B) **plus** per-model specials (E+F): either header-carried special IDs or `--raw` only. Best sub-0.6B battery score (6/10) makes it the first *useful* non-Qwen3 target. |
| validation vehicle | **Qwen2.5-0.5B-Instruct** | `Qwen2ForCausalLM` | hidden 896, interm 4864, 24L, 14/2 heads, head_dim **64 derived** (absent in config), vocab 151936, tied=true | **identical** (im_start 151644, im_end 151645, eos [151645,151643]) | Layout branch only (A+B). Chat template works as-is. **Not recommended as an end product**: older, and already measured slower than Qwen3-0.6B with no quality win. Its only value is as the cheapest proof that the generic no-QK-norm branch works before doing SmolLM2 specials. Skippable if the branch is implemented generically and tested directly on SmolLM2 `--raw`. |
| 2 | Qwen3-4B | `Qwen3ForCausalLM` | dim 2560, interm 9728 — all ≤16384 | same family | **Probably zero code.** Untested; needs BF16 download (~8 GB on a 2.19 GB-free C: — storage-blocked today). |

**Correction (2026-12-11):** an earlier draft ranked Qwen2.5 first. That was a
framing mistake: "cheapest to adapt to" was treated as "most worth adapting to."
Qwen2.5's advantage is purely as an engineering stepping-stone (same specials,
same vocab family, simplest first test of the layout branch). The older
Llama-style architecture is worth supporting because it is the *template* many
models share — plain dense GQA + SwiGLU + RoPE + GPT-2 BPE — so one branch
unlocks a whole family, whereas newer models trend hybrid (linear attention,
convolution blocks, MoE) and each needs its own backend. Older ≠ smarter:
Qwen2.5-0.5B itself is not better than the already-supported Qwen3-0.6B.
| — | LFM2.5-350M, Gemma 3/4, Qwen3.5, MiniCPM5, MoE anything | — | — | — | **Out.** Different backends (conv blocks, linear attention, MoE experts, multimodal). Not a layout branch. |

Both priority models are `needs_code` verdicts from the MCP
`llmasm_compatibility` tool — **no shape blockers**, only the missing
no-QK-norm branch.

## 3. Implementation sketch (smallest useful change set)

Order matters: land the flag-gated layout branch first, prove it on Qwen2.5
(whose specials already match), then generalize specials for SmolLM2.

1. **`constants.inc`**: add `CTX_QK_NORM` (next free ctx offset after
   `CTX_ROPE_THETA` at 212 — note `CTX_FP16_SCALES` 376/`CTX_SCALE_SHIFT` 380
   already exist; use a free slot ≤391 e.g. 216 is `CTX_BUF_X`... use offset
   **384+8=392 is `CTX_SIZE`** → append *before* `CTX_SIZE` by bumping it, or
   reuse the reserved bytes. Simplest: define `CTX_QK_NORM 216` is taken; add
   new field at the end and update `CTX_SIZE` accordingly.)
2. **Loader** (`transformer.asm` ~line 129): read `HDR_FLAG_QK_NORM` into
   `CTX_QK_NORM` (mirror the existing `HDR_FLAG_FP16_SCALES` handling).
3. **Forward §3c** (lines 763–796): wrap the q/k norm loops in
   `cmp qword [rbx+CTX_QK_NORM],0 / je .qnorm_done` style gates.
4. **Layer pointer recipe** (lines 684–697): when `CTX_QK_NORM==0`, advance
   `post_norm` by `dim*4` only (skip the two `head_dim*4` norm vectors).
   The 7 projection pointers after that are offset-derived, so they follow
   automatically. **Exporter must emit the matching layout** (omit the two
   norm writes) and clear flag bit 2.
5. **Exporter** (`export_weights.py`): make `q_norm`/`k_norm` reads conditional
   on config/architecture (`--no-qk-norm` flag or arch detection); write
   per-model EOS ids + read specials from `tokenizer_config.json` instead of
   hardcoding 151645/151643 (lines 328–329).
6. **SmolLM2 specials (phase 2)**: carry `im_start`/`im_end`/`think` ids in
   header spare fields (offsets 112–127 region) or a new `HDR_` pair, and make
   `tok_build_chat_prompt` read them from `g_ctx`. Until then SmolLM2 runs
   `--raw` only — acceptable for benchmarking, not for chat.
7. **Gate**: `scripts/verify_ref.py` must gain a no-QK-norm mode (it currently
   parses q/k norms unconditionally, lines 115–133) before any new artifact is
   trusted. Then export Qwen2.5-0.5B, run, compare logits vs llama.cpp.

Estimated size: ~30 lines of asm (flag read + 2 gates + pointer branch),
~20 lines of exporter, ~30 lines of verify_ref. **No matmul/math kernel edits.**

Explicitly **not** in this plan: Q4 kernels (the 1.75× lever — separate
project), untied lm_head section (assumption D), LFM/Gemma/MoE backends.

## 4. Runtime-vs-code bottlenecks across the project

| Part | Bottleneck type | Evidence |
|---|---|---|
| CPU decode tok/s | **Runtime** (memory bandwidth) | 36.0 tok/s @ 0.397 GB Q4_K_M vs 25.6 @ Q8_0 on the *same model* — bytes/token predicts speed; 1.7B (2.79× bytes) is 3.36× slower. Roofline: ~14 GB/s effective on this DDR4 box. |
| `llmasm` usefulness | **Code** (missing quant + arch branches) | Q8_0-only (no Q4 kernel) + Qwen3-only layout (A/B above). The kernel itself is *faster* than llama.cpp at Q8_0 (33.8 vs ≈25.6 tok/s on 0.6B) — the deficit is coverage, not speed. |
| `.asmbin` export | **Runtime** (one-off, ~2 min @1.7B) | 113.66 s measured. Amortized to zero; not on any serving path. |
| Benchmark trustworthiness | **Runtime/host state** | Three corruptions this session from concurrent load (inverted thread sweep; 13.46 vs 36.0 control; stale 4.16 t/s). Fix is protocol (idle host, serial, warm cache, control re-run), not code. Default budget now 120 s/model, 3 thread counts × 3 reps (`docs/cpu-inference/requests-log.md`). |
| Quality ranking | **Code/method** | 10-question hand battery is a smoke test, not a ranking metric. Official suite (`llama-perplexity` + standard MC benchmarks) is the upgrade; `lm-evaluation-harness` is not installed in this venv (checked: `import lm_eval` fails) — installing it is a deliberate, separate step. |
| Disk | **Runtime/environment** | C: 2.19 GB free (WSL `df` shows 887 GB — fiction). Deleting shards freed WSL-internal space only; vhdx compaction needs `wsl --shutdown`, not run unattended. Blocks Qwen3-4B BF16 download (~8 GB). |
| RAM ceiling | **Runtime/hardware** | 6 GiB caps everything at ≤4B Q4. 8B/14B/27B/Qwen4 are RAM purchases, not disk purchases. |
| Windows GPU path | **Runtime/environment** | WSL has no `/dev/dri` (llvmpipe only); Vega 8 reachable only from Windows Vulkan. Durable staging folder `C:\Users\jonmo\llama-bench-durable` exists; `%TEMP%` staging was wiped by Windows cleanup once already. |

**One-line summary:** the machine is bandwidth- and RAM-bound at runtime;
every *remaining* lever except buying RAM is a code task — Q4 kernel in
`llmasm`, no-QK-norm branch, per-model specials, and the official benchmark
suite. Those four are all unblocked by anything except time.
