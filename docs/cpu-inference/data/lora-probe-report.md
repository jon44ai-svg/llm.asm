# WS7 LoRA probe — merge-at-export prototype (no runtime adapter)

Date: 2026-12-12 (UTC). Workstream WS7 (`probe` class, re-dispatch after the
2026-12-12 session crash; first dispatch `bg-10-036f3ef8` left no files).
Worktree: `/home/jon/.commandcode/worktrees/llm.asm/ws7-lora`.
Deliverables: `scripts/lora_merge_probe.py` (this probe) + this report +
`docs/cpu-inference/progress/updates-ws7.jsonl`. **No engine edits, no
benchmarks, no downloads.** Runtime adapter application is explicitly **not**
prototyped — this report compares it on paper only.

## 0. TL;DR

- **Merge-at-export is the right seam for this repo.** PEFT merge
  `W += (alpha/r) * B@A` in float, inserted between `read_tensor_f32()` and
  `quantize_matrix_q8_0_row_split()` in `scripts/export_weights.py`, reuses
  the proven Q8_0 export path unchanged, adds **zero runtime matvecs**, and
  needs **no format change**. Cost: one adapter file per exported artifact
  (adapters cannot be swapped without re-exporting).
- **Runtime adapters on this bandwidth-bound 6 GiB box are a tax, not a
  feature**: +14 extra matvecs per layer per token (7 targets × A then B) and
  — worse — streaming the whole adapter every token. At rank 64 on
  Qwen3-0.6B that is **77.0 MiB fp16 per token ≈ 20.4 % of the Q4_K_M base
  bytes/token** (measured GGUF 396,705,472 B), i.e. up to ~20 % slower decode
  on a machine whose speed is bytes/token (`hardware-baseline.md`,
  `README.md`). Rank 8 costs 2.5 %. FLOPs are trivial (≤6.8 %); **bytes are
  the penalty**.
- **Re-quantization is the quality risk of merging, and it is quant-dependent.**
  Merging into BF16 then quantizing once (Q8_0 `.asmbin`: 8-bit, per-32-block
  scales) loses little. Merging into an already-Q4_K base by
  dequantize→merge→requantize-Q4_K double-quantizes and can wash out a small
  delta: Q4_K has 16 levels per 32-block with super-block `(scale, min)`
  pairs; a delta below ~half a Q4_K step in a block rounds away. **Rule:
  merge in float from the BF16 source, quantize once.** Never merge into a
  quantized artifact.
- **No real adapter was found on disk** (searched `models/` in both trees +
  HF cache, read-only; `peft` not installed). The probe therefore proves
  algebra on a tiny labelled **SYNTHETIC** adapter (seeded, toy dims) pushed
  through real safetensors files, plus a real-shape test at Qwen3-0.6B layer
  shapes. Forward equivalence `≤ 2.4e-07` (synthetic, bound `1e-6`) and
  float64-ideal identity `≤ 1.5e-08`. Nothing here proves anything about a
  trained adapter's quality, scale, or licence — those need a real file.

## 1. What was searched (read-only) and what the probe proves

Search (2026-12-12, read-only): `adapter_config.json` /
`adapter_model.safetensors` under
`/home/jon/code/withcursor/llm.asm/models`,
`/home/jon/.commandcode/worktrees/llm.asm/ws7-lora`, and
`~/.cache/huggingface` (which holds only Qwen3-0.6B/1.7B bases + an unrelated
laya snapshot). **None found.** `import peft` fails in both system Python
3.14.6 and the repo venv — the probe deliberately does not depend on PEFT;
it implements the documented PEFT file layout directly on numpy +
`export_weights` readers, which is also what a future exporter integration
would do.

`scripts/lora_merge_probe.py` modes:

| Invocation | Behaviour |
|---|---|
| `python3 scripts/lora_merge_probe.py` | SYNTHETIC self-test (default): builds seeded toy adapter+base in a temp dir, writes real `adapter_model.safetensors`/`model.safetensors`/`adapter_config.json`, re-reads via `export_weights` readers, merges, verifies. Exit 0/1. |
| `--adapter-dir D --base-dir M [--json-out F] [--out-dir O]` | Real merge: discovers pairs in `D/adapter_model.safetensors`, reads `config.r`/`lora_alpha`, merges against `M/model.safetensors` (or first `model-*.safetensors` shard), prints per-target stats, optionally writes merged **float** (unquantized) `model.safetensors` to `O`. |
| `--adapter-dir D` alone | Stats-only against a zero base (`delta_fro_rel` reported `n/a`). |

Discovery contract (PEFT safetensors layout):

- Keys: `base_model.model.<target>.lora_A.default.weight` `[r, in]`,
  `base_model.model.<target>.lora_B.default.weight` `[out, r]`. The probe
  also accepts a missing adapter-name segment (`...lora_A.weight`), resolves
  `<target>` against candidate base keys (`<target>.weight`,
  prefix-stripped variants, `model.`-prefixed variant) and **requires the
  candidate that exists in the base header** — prefix guessing cannot
  silently mis-merge. Unpaired A/B, rank mismatch, `r` disagreement with
  config (warns, uses `A` rows), multiple named adapters, and missing
  `lora_alpha` are hard errors (exit 2). `alpha_pattern` substring entries
  override `lora_alpha` per target. Non-LoRA tensors (e.g. a
  `modules_to_save` lm_head copy) are reported as passthrough, never merged.
- `use_rslora=true` prints a loud warning and still merges with classic
  `alpha/r` per this brief — **results are invalid for rsLoRA adapters**
  (PEFT uses `alpha/sqrt(r)` there). Flagged, not silently wrong.
- Merge is float32 with a float64 ideal check:
  `delta = float32(scaling) * float32(float64(B) @ float64(A))`,
  `W_new = float32(W + delta)`. Stats per target: base/merged/delta
  min/max/mean/std/Frobenius, `delta_fro_rel_to_base`, max-abs error vs the
  float64 ideal (bound `1e-5 * max|W_new|`), and forward residual
  `max|(W_new)x − (Wx + s·B(Ax))|` over random probes (synthetic bound
  `1e-6` absolute; real-base bound scaled by magnitude).

Observed results (full command log in §6):

- Synthetic (5 targets, `r=4`, `alpha=8`, scaling 2): identity max-abs
  `9.3e-09 … 1.5e-08`; forward max-abs `8.9e-08 … 2.4e-07` — **≤ 1e-6 as
  required**. The synthetic delta is deliberately large
  (`delta_fro_rel ≈ 0.73–0.91`, random unit-scale factors) — it proves
  algebra, not trained-adapter behaviour.
- Real-shape CLI test (Qwen3-0.6B layer-0 shapes, all 7 projections,
  `r=8`, `alpha=16`): identity `7.2e-09 … 1.0e-08`; forward `9.0e-07 …
  3.0e-06` against scaled bounds `4.2e-05 … 7.3e-05`. Merged float export
  verified readable. (Test fixtures live in the session scratchpad, not the
  repo — they are synthetic tensors at real shapes, labelled as such.)

## 2. Merge-at-export vs runtime adapter — the comparison

Notation: adapted linear `y = Wx`, `W ∈ R[out,in]`, adapter `A ∈ R[r,in]`,
`B ∈ R[out,r]`, scaling `s = alpha/r`. Runtime form:
`y = Wx + s·B(Ax)`. Merged form: `y = (W + s·BA)x`. Algebraically identical
in exact arithmetic; they differ in cost, residency, swapping, and where
quantization error lands.

| Axis | Merge-at-export | Runtime adapter |
|---|---|---|
| Extra matvecs / token | **0**. One `B@A` per tensor, once, at export. | **+2 per adapted target** (A-matvec then B-matvec). All 7 projections adapted → **+14 matvecs/layer/token** (base has 7) — matvec *count* doubles, but widths are `r`-thin. |
| Extra FLOPs / token | 0 | `2r(in+out)` per target. Full-7 Qwen3-0.6B: r8/r16/r64 = **10.1 / 20.2 / 80.7 MFLOP** vs base ≈1.19 GFLOP/token → **0.85 % / 1.70 % / 6.80 %**. 1.7B: 17.4/34.9/139.5 MFLOP → 0.51 %/1.03 %/4.10 %. FLOPs never bind here. |
| Bytes streamed / token | 0 (delta fused into W) | Whole adapter re-read every token (decode is bandwidth-bound): see §3 — up to **20.4 %** of base bytes/token at r64/0.6B. This, not FLOPs, is the runtime penalty. |
| Residency under 6 GiB | Adapter file transient at export only; artifact size unchanged. | Adapter resident (fp16/f32/Q8) for the whole run; §3 totals are small vs 6 GiB but compete with KV cache + mmap pressure. |
| Adapter swapping | Re-export per adapter (~export time; Q8_0 1.7B export measured 113.66 s in `llmasm-extension-plan.md`). | Swap file, no re-export. The one genuine runtime advantage. |
| Quantized base | Merge in float **before** quantize → quantizer sees merged weights once. | Keep base quantized; adapter applied in float on top — no requantization of W at all. |
| Engine change | None (exporter seam only, §5). | Loader + forward-pass branch + per-target A/B pointers — hot-path asm. Explicitly out of scope for WS7. |
| Failure surface | Wrong pairing/scaling baked into artifact (mitigated by probe checks). | Wrong pairing/scaling at load; plus peak-RAM and bandwidth costs every run. |

**Verdict for this repo:** merge-at-export. The engine is bandwidth-bound and
RAM-capped; runtime adapters pay bytes/token forever to save a one-off
re-export. Swapping convenience belongs to llama.cpp, which already does
runtime LoRA — use that when swapping matters (§4).

## 3. A/B residency at rank 8/16/64 under 6 GiB (exact arithmetic)

Assumptions (verified configs): Qwen3-0.6B `dim=1024, inter=3072, L=28,
q_dim=2048, kv_dim=1024`; Qwen3-1.7B `dim=2048, inter=6144, L=28` (same
q/kv dims). All-7-target adapters; per-layer params
`r·[(dim+q)+(dim+kv)+(dim+kv)+(q+dim)+3·(dim+inter)]`
(q,k,v,o,gate,up,down). fp16=bfloat16=2 B/param; Q8 column assumes
Q8_0-like 1.0625 B/param (34 B/32 elems) for illustration only — no Q8
adapter format is claimed to exist in GGUF (§4).

| Model | r | Params (28 layers) | fp16/bf16 | f32 | % of base params | fp16 as % of Q4_K_M GGUF bytes/token* |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 8 | 5,046,272 | **9.62 MiB** | 19.25 MiB | 0.85 % | 2.54 % |
| Qwen3-0.6B | 16 | 10,092,544 | **19.25 MiB** | 38.50 MiB | 1.70 % | 5.09 % |
| Qwen3-0.6B | 64 | 40,370,176 | **77.00 MiB** | 154.00 MiB | 6.80 % | 20.35 % |
| Qwen3-1.7B | 8 | 8,716,288 | **16.62 MiB** | 33.25 MiB | 0.51 % | 1.57 % |
| Qwen3-1.7B | 16 | 17,432,576 | **33.25 MiB** | 66.50 MiB | 1.03 % | 3.15 % |
| Qwen3-1.7B | 64 | 69,730,304 | **133.00 MiB** | 266.00 MiB | 4.10 % | 12.59 % |

\* GGUF bytes measured on disk 2026-12-12: 0.6B Q4_K_M 396,705,472 B;
1.7B Q4_K_M 1,107,409,472 B. Attention-only adapters (q,k,v,o) are ~45 %
(0.6B) / ~37 % (1.7B) of the all-7 totals, e.g. 0.6B r16 attn-only = 8.75 MiB
fp16 — same conclusions, smaller numbers.

Reading against the 6 GiB ceiling (`free -g` ≈6 GiB total;
`hardware-baseline.md`): even the largest case (1.7B r64 f32, 266 MiB) is
**4.4 % of RAM** — residency per se never OOMs alongside a ≤4B Q4 base. The
binding constraint is not capacity but **streaming**: decode re-reads the
adapter every token, so r64 runtime LoRA on 0.6B spends ~1/5 of its memory
bandwidth budget on the adapter. Under merge-at-export all of this is
moot at runtime; the one-off merge costs `Σ 2·out·in·r` ≈ 7.0/14.1/56.4
GFLOP (0.6B r8/16/64) — seconds of numpy, vs a 113.66 s full export.

## 4. GGUF-LoRA naming — verified vs unverified (flagged, not asserted)

No llama.cpp checkout and no `gguf` pip package exist on this machine
(bounded search 2026-12-12), and downloads are out of scope for WS7. So
GGUF *adapter* naming below is split by evidence strength. Do not quote the
unverified half as fact.

**VERIFIED (local, this session):**

- Local base GGUF `Qwen3-0.6B-Q4_K_M.gguf` (arch `qwen3`, 310 tensors) names
  per-layer weights `blk.{l}.attn_q.weight`, `attn_k`, `attn_v`,
  `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` (+ `attn_norm`,
  `ffn_norm`, `attn_q_norm`, `attn_k_norm`), dims in ggml `[cols, rows]`
  order — read with `scripts/gguf_import.py` (`GGUF.tensor_f32` →
  HF `[rows, cols]`). **No `lora` substring in any local base tensor name.**
  HF↔GGUF base mapping for Qwen3 dense (from names+shapes just read):
  `self_attn.q_proj ↔ attn_q`, `k_proj ↔ attn_k`, `v_proj ↔ attn_v`,
  `o_proj ↔ attn_output`, `mlp.gate_proj ↔ ffn_gate`, `up_proj ↔ ffn_up`,
  `down_proj ↔ ffn_down`.
- PEFT safetensors side (implemented + exercised by the probe): keys
  `base_model.model.<HF target>.lora_{A,B}.default.weight`, shapes
  `A:[r,in]`, `B:[out,r]`, `adapter_config.json` fields `r`, `lora_alpha`,
  `target_modules`, optional `alpha_pattern`, `use_rslora`. This is the
  standard PEFT layout the probe parses; it is verified *as implemented*
  (round-trip through real files), not against a trained PEFT checkpoint
  (none on disk).

**UNVERIFIED (from general llama.cpp knowledge; no local primary source):**

- That llama.cpp GGUF LoRA files name tensors like
  `blk.{l}.attn_q.lora.{A,B}` (or `.lora_A/.lora_B`), carry scale metadata
  such as `adapter.lora.alpha` / per-tensor `...lora.alpha`, and are
  produced by `convert_lora_to_gguf.py` from PEFT checkpoints. **None of
  this was checked against a local checkout, a local LoRA GGUF, or fetched
  source in WS7.** Treat every string in this paragraph as a hypothesis to
  confirm by reading `convert_lora_to_gguf.py` / ggml adapter loading in a
  real llama.cpp tree before writing any GGUF-LoRA importer.
- Adapter tensor dtypes in GGUF LoRA (commonly F16/F32) and whether the
  runtime applies `alpha/r` vs a stored per-tensor alpha — also unverified.

Practical consequence: a future GGUF-LoRA path needs (a) a real llama.cpp
checkout to read the converter + loader, (b) one real PEFT→GGUF adapter
pair same-base/same-training-seed to diff `B@A` in float, and (c) the
HF↔GGUF name map above (verified) plus the adapter-name map (to verify).
Until then the only supported path in this repo is PEFT safetensors →
merge-at-export (§5), which needs no GGUF-LoRA knowledge at all.

## 5. Where merge plugs into export_weights (design, not implemented)

`scripts/export_weights.py::export_model()` reads each projection with
`read_tensor_f32()` then calls `quantize_matrix_q8_0_row_split()`. The merge
seam is exactly between them:

```
mat = read_tensor_f32(sf, hdr, data_offset, name)      # existing
if adapter has target == name:                          # NEW (probe logic)
    mat = mat + scaling * (B @ A)  in float             # reuse probe merge_one
out.write(quantize_matrix_q8_0_row_split(mat, ...))     # existing, unchanged
```

Notes for whoever integrates (WS1/exporter owner — WS7 did not touch it):

- Reuse `lora_merge_probe.discover_pairs` / `scaling_for` / `merge_one`
  rather than re-deriving pairing. The probe's candidate-key resolution must
  run against the base header (`hdr`) so a wrong-prefix adapter errors
  instead of silently skipping a target.
- Targets not in `proj_specs` (embeddings, lm_head, norms) must pass
  through untouched unless explicitly opted in; a LoRA on `embed_tokens`
  would need its own decision (tied lm_head in this exporter asserts
  `embed == lm_head` exact — merging only one side breaks that assert).
- Biases: PEFT `bias="none"` is the probe's tested case. `bias="lora_only"` /
  `"all"` checkpoints carry `...lora_bias` tensors the probe reports as
  passthrough today — merging those needs an additive-bias step in the
  engine, which Qwen3 dense projections here do not have (`attention_bias:
  false`). Flagged, not handled.

## 6. Re-quantization quality implication (the Q4_K warning)

Merging changes weights; quantizing after merging quantizes *different*
weights than the base quantizer saw. Three regimes, worst last:

1. **Merge in BF16, quantize once (recommended).** `W_merged` in float →
   Q8_0 (`.asmbin`, per-32 symmetric int8, scale = amax/127 per block) or
   Q4_K once. Error is the ordinary quantization error of the merged model —
   the same error class as quantizing any full fine-tune. For Q8_0 the
   relative step is ~1/127 of block amax; trained-adapter deltas that
   survive in float overwhelmingly survive Q8_0. (No trained adapter was
   available to measure delta-vs-step; this is a scaling argument, not a
   measurement — the probe prints `delta_fro_rel` per target precisely so a
   future real run can check delta magnitude against block steps.)
2. **Dequantize Q8_0 base → merge → requantize Q8_0.** Adds one extra
   rounding round-trip; still 8-bit, loss modest but strictly worse than
   (1), plus the base Q8_0 error is now baked under the delta.
3. **Dequantize Q4_K base → merge → requantize Q4_K (avoid).** Q4_K blocks
   (256-elem super-blocks, 8 sub-blocks of 32, `(d·scale_j, dmin·min_j)`
   affine pairs, 16 levels: `gguf_import._q4k_ggml`) have ~16× coarser
   steps than Q8_0. A delta smaller than ~half a `d·scale` step in a
   sub-block rounds to nothing there, and the affine `(scale,min)` refit
   can shift the whole sub-block's levels. Small-rank adapters (r8 deltas
   are low-rank perturbations, typically ≪ base Frobenius norm on real
   training — unlike this probe's synthetic ~0.7–0.9 ratios) are exactly
   the deltas most at risk of being quantized away. Runtime application
   over a Q4_K base avoids this entirely (delta stays float) — which is
   llama.cpp's model — but then §2's bandwidth tax applies. **If merged
   output must be ≤4-bit, merge from BF16 and accept single quantization;
   never merge through a quantized intermediate.** Also note Q4_K_M mixed
   quants (some tensors Q6_K) complicate any dequantize-merge-requantize
   shortcut further.

Corollary for `.asmbin` today: the only quantizer is Q8_0, so regime (1) is
the native path and the risk is low. The Q4_K warning binds if/when a native
Q4_K exporter (WS1) grows a merge option — implement merge-before-quantize
there too, from the same float seam.

## 7. Licence / quant caveats

- **Base licence flows through the merge.** Qwen3 dense bases here are
  Apache-2.0 (`docs/cpu-inference/sources.md`) — merging an adapter into
  them and redistributing the merged weights stays Apache-2.0 territory
  (keep notices; the adapter's own licence also applies to the combined
  work — check both before publishing a merged artifact). This is general
  information, not legal advice.
- **Adapter licence is per-checkpoint and unknown until a real file
  exists.** Many community LoRAs inherit the base licence; some restrict
  commercial use or require attribution to a dataset. `adapter_config.json`
  does not carry a licence field — read the checkpoint's model card/README
  before redistributing anything merged from it. WS7 found no adapter, so
  no licence determination was possible.
- **LFM note:** `finetuning-and-asmbin.md` records LFM2.5 as `lfm1.0`
  (non-Apache) with a hybrid arch this exporter cannot ingest anyway —
  LoRA-merge questions for LFM are moot here (wrong arch + stricter terms).
- **Quant caveat restated:** a merged BF16 model quantized to Q8_0/Q4_K is
  a new quantized artifact, not the adapter author's tested artifact.
  Quality claims from the adapter card (often measured in BF16 or via
  runtime LoRA on a specific quant) do not transfer automatically —
  re-run the QA battery / perplexity on the merged artifact before
  believing them. Runtime-LoRA-on-Q8_0-baseline vs merged-then-Q8_0 will
  differ by one quantization round; expect small deltas, measure them.

## 8. Checks run (exact commands + outcomes)

Environment: worktree `/home/jon/.commandcode/worktrees/llm.asm/ws7-lora`,
branch `worktree-ws7-lora`; Python 3.14.6, numpy 2.5.5, safetensors 0.8.0
visible; `peft` absent (both pythons) — probe needs only numpy +
`export_weights`. No benchmarks run (per brief; also host-contention rules).

| # | Command | Outcome |
|---|---|---|
| 1 | `cd ws7-lora && pwd; git status; grep WS7/LoRA docs+plan` | Pinned worktree verified; WS7 = handoff item 7 (LoRA spike); dashboard format read from main tree `progress/dashboard-format.md` (absent in worktree at dispatch). |
| 2 | Adapter search: `find`/`fd` for `adapter_config.json`/`adapter_model.safetensors` in both `models/` trees + `~/.cache/huggingface` | **None found.** Local HF caches hold bases only. |
| 3 | `python3 scripts/lora_merge_probe.py` (SYNTHETIC) | PASS exit 0: 5 pairs, identity ≤1.5e-08, forward ≤2.4e-07 (<1e-6 bound); passthrough lm_head correctly excluded. Re-run after patches: identical. |
| 4 | Real-shape fixture (scratchpad): all-7 Qwen3-0.6B layer-0 shapes, r8/alpha16, via CLI `--adapter-dir/--base-dir` | PASS exit 0: 7 pairs verified; merged float safetensors written (61 MiB for one layer's 7 tensors at real shapes). |
| 5 | Stats-only `--adapter-dir` (no base) | PASS exit 0 (`delta_fro_rel=n/a`). |
| 6 | Error paths: missing adapter dir; `--base-dir` without `--adapter-dir` | Exit 2 both, clear stderr. |
| 7 | `python3 -m py_compile scripts/lora_merge_probe.py` | OK (after each patch round). |
| 8 | Residency arithmetic script (configs above) | Tables in §3; merge FLOPs §2/§3. Recomputable from the two `config.json` files + measured GGUF sizes. |
| 9 | GGUF base-name check via `scripts/gguf_import.py` on local `Qwen3-0.6B-Q4_K_M.gguf` | 310 tensors, names in §4; no lora tensors (expected — base file). |

Not run, deliberately: engine builds/tests (no engine edits), benchmarks
(forbidden by brief), any network fetch (forbidden by brief — hence §4
unverified flags), `make check` (nothing built; probe is standalone Python,
compile-checked; exporter untouched so its behaviour is unchanged).

## 9. Open questions / smallest next steps

1. **Real adapter smoke test (smallest next step).** Drop one small PEFT
   checkpoint (e.g. any r8/r16 Qwen3-0.6B adapter) into
   `models/<adapter>/` in the *main* tree by coordinator decision, then:
   `python3 scripts/lora_merge_probe.py --adapter-dir models/<adapter> --base-dir models/qwen3-0.6b-bf16 --json-out /tmp/stats.json`.
   Check per-target `delta_fro_rel` + forward residuals on *trained* scales;
   confirm `use_rslora` handling need. No download was attempted in WS7.
2. **GGUF-LoRA verification.** Needs a llama.cpp checkout (coordinator
   asset): read `convert_lora_to_gguf.py` + adapter loader, confirm §4
   unverified names/scales, diff one converted adapter vs PEFT float merge.
3. **Exporter integration (owner: exporter/WS1).** Add the §5 seam behind a
   `--adapter-dir` flag in `export_weights.py`; gate with
   `scripts/verify_ref.py` logits on merged vs runtime-LoRA (llama.cpp)
   for the same adapter+base. WS7 supplies `merge_one`/`discover_pairs`/
   `scaling_for` as the importable core.
4. **Bias/embed targets.** Decide policy for `lora_bias`, `modules_to_save`,
   embed/lm_head adapters before any integration claims completeness.

## 10. Files

- `scripts/lora_merge_probe.py` — NEW. Probe (§1). ~480 lines.
- `docs/cpu-inference/data/lora-probe-report.md` — NEW. This report.
- `docs/cpu-inference/progress/updates-ws7.jsonl` — NEW. Dashboard rows
  (append-only; coordinator merges into main `estimates.jsonl` verbatim).
- No other files changed. No writes to the main tree.
