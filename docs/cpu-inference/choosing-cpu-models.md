# Choosing a quantized LLM for CPU-only consumer hardware

Scope: how to pick a model and quantisation for **CPU-only** inference on a small
consumer machine, then a concrete shortlist that extends this repo's Qwen3 work.
Nothing here is a leaderboard; it is a budget-and-measurement procedure with the
numbers for *this* machine filled in.

Target machine (measured, see [`hardware-baseline.md`](hardware-baseline.md)):
AMD Ryzen 5 3450U, 4C/8T, AVX2+FMA+F16C, **no AVX-512/VNNI**, **4 MiB L3**,
**6 GiB RAM**, **~15 GB disk**, and — relevant only as a contrast — a Vega 8 iGPU
that is reachable from Windows but not from WSL.

Companion files:

- [`hardware-baseline.md`](hardware-baseline.md) — what the machine actually is
- [`sources.md`](sources.md) — every architecture/size claim with its URL
- [`llamacpp-cpu-vs-gpu.md`](llamacpp-cpu-vs-gpu.md) — measured CPU vs GPU numbers
- [`data/decode-2026-11-27.tsv`](data/decode-2026-11-27.tsv) — raw thread sweeps

---

## 1. The one model that explains everything on CPU

CPU decode of a dense transformer is **memory-bandwidth-bound**, not
compute-bound. Each generated token streams every weight through the core once, so

```
decode tok/s  ≈  effective memory bandwidth  /  bytes read per token
bytes/token   ≈  number of weight bytes  (+ KV cache growth)
```

Three consequences decide almost every choice below:

1. **Quantisation is a direct speed multiplier on CPU.** Decode speed scales
   roughly with bytes/weight, so Q4 is near-2× Q8 in theory and ~1.75× in practice
   here (measured: 44.8 vs 25.6 tok/s for the same model at Q4_K_M vs Q8_0).
   (Notation: q1/q2/q3/q4 — e.g. Q4_K_M, Q2_K_S — denote bit-widths, not Qwen generations.)
2. **Parameter count is a direct speed divisor.** Going 0.6B → 1.7B triples the
   bytes, so expect ~3× slower decode at the same quant.
3. **Compute only matters when many tokens are processed at once** — i.e. prompt
   prefill (measured 133 tok/s GPU vs 64 tok/s CPU) — or with MTP/speculative
   decoding. Single-token decode does not care how fast the ALUs are.

Caveat that keeps this honest: `llama.cpp` benchmarks show decode speed varying
**non-monotonically** with quant (an 8B at Q2_K_S is faster than Q4_K_M, but Q8_0
is slower still) because low-bit formats need dequantisation work that partly
cancels the bandwidth saving. Read the measured table, not the theory, before
committing to a very low quant.

---

## 2. Derive the budget before looking at any model

Do this first, in this order. It eliminates most of the catalogue for free.

| Step | Rule | This machine |
|---|---|---|
| **Usable RAM** | Leave 1–1.5 GiB for the OS plus your app; WSL/desktop sessions eat more | 6 GiB total → ~4.5–5 GiB usable |
| **Context** | Decide the context you actually need, then price the KV cache, not the reverse | 4K is plenty for chat/RAG snippets |
| **Disk** | Check the *real* volume, not `df` inside WSL | 14.6 GB on `C:` |
| **Threads** | Use physical cores; oversubscribing hurts | 4 (measured optimum, §5) |

**KV cache is not free.** For Qwen3, KV bytes/token =
`layers × kv_heads × head_dim × 2 (K and V) × element size`. At FP16:

| Model | KV/token | KV @ 4K ctx | KV @ 32K ctx |
|---|---:|---:|---:|
| Qwen3-0.6B (28L, 8 KV, 128) | 112 KiB | 448 MiB | 3.58 GiB |
| Qwen3-1.7B (28L, 8 KV, 128) | 112 KiB | 448 MiB | 3.58 GiB |
| Qwen3-4B (36L, 8 KV, 128) | 144 KiB | 576 MiB | 4.50 GiB |
| Qwen3-8B (36L, 8 KV, 128) | 144 KiB | 576 MiB | 4.50 GiB |

So a 32K-context 4B needs ~4.5 GiB of KV alone, before weights. On a 6 GiB box
that is disqualifying. Quantising the KV cache (`-ctk q8_0 -ctv q8_0`) halves it
again and is the cheapest lever available for long context.

**Fitting rule of thumb:** `weights + KV + ~0.7 GiB runtime ≤ usable RAM`.
At Q4_K_M that gives roughly `≤3 GiB weights` → **≤4B-class models** on this
machine. 8B is technically loadable but leaves nothing for context.

---

## 3. The selection procedure

1. **Filter by licence and architecture** you can actually run (see §6 — your
   runtime decides this, not the model).
2. **Filter by RAM** with the fit rule. On 6 GiB that is ≤4B, no exceptions.
3. **Pick the smallest model that clears your quality bar**, not the largest that
   fits. Decode speed is linear in parameters and context is quadratic in KV; on
   this class of machine a 1.7B at 4K context usually beats a 4B at 1K.
4. **Pick the quant by measurement**, starting at Q4_K_M, then try one step down
   (IQ4_XS / Q3_K_M) and one up (Q6_K). Stop where quality drops noticeably.
5. **Benchmark it yourself.** Vendor and community tok/s figures are meaningless
   without stating CPU, thread count, quant and prompt length — and the same
   release on WSL vs Windows here differs by 36% on identical hardware.
6. **Keep a second, smaller model** for latency-sensitive paths (titles,
   classification, routing) and reserve the larger one for real work.

Non-negotiable measurement hygiene: same model file, same prompt/generation
lengths, warm runs, ≥3 repeats, report median ± spread, and say which OS and
thread count produced each number.

---

## 4. Qwen3 shortlist (start here)

Qwen3 dense is **Apache-2.0**, and every size uses the *same* architecture
(QK-Norm + split-half RoPE + SwiGLU + GQA, `rope_theta = 1e6`, vocab 151936),
which is why it is the right family to extend this repo with: one loader covers
all of them.

| Model | Layers | Hidden | Q/KV heads | Q4_K_M | Q8_0 | Measured decode (Q4 / native Q8_0) | Fit on 6 GiB (CPU) | Verdict |
|---|---|---:|---|---:|---:|---|---|---|
| Qwen3-0.6B | 28 | 1024 | 16/8 | 0.40 GB | 0.64 GB | **36.0 / 33.8 tok/s** | Easy: ~0.6 GiB RSS + 0.45 GiB KV @4K | **Already in this repo; the CPU baseline** |
| Qwen3-1.7B | 28 | 2048 | 16/8 | 1.11 GB | 1.83 GB | **10.7 / 9.4 tok/s** (1.71 GiB RSS), **QA 9/10** | Comfortable: ~1.7 GiB weights + 0.45 GiB KV | **Best quality that runs at usable speed** |
| Qwen3-4B | 36 | 2560 | 32/8 | 2.50 GB | 4.28 GB | ~5 tok/s (estimate) | Q4 fits at 4K ctx (~2.9 GiB total); Q8_0 **exceeds RAM** | Best quality that still fits |
| Qwen3-8B | 36 | 4096 | 32/8 | 5.03 GB | 8.71 GB | not runnable | Weights alone ≈ total RAM | **Out** on this machine |
| Qwen3-14B / 32B | — | — | — | 9.00 / 19.76 GB | — | — | — | **Out** (RAM and disk) |

Measured numbers are from [`data/qwen3-1.7b-report.md`](data/qwen3-1.7b-report.md)
(4 threads, idle host, warm cache); see that file for ranges and scaling analysis.

Sizes from `unsloth/Qwen3-*-GGUF` (per-layer dynamic quants available as
`UD-Q4_K_XL` at the same price); Qwen's own repos publish only Q8_0 for
0.6B/1.7B. Citations in [`sources.md`](sources.md) §2.

**Recommended order:**

1. **Qwen3-1.7B Q4_K_M (1.11 GB)** — the default pick. Same config shape as
   0.6B (28 layers, 16/8 heads, head_dim 128), so the existing loader and
   `scripts/export_weights.py` accept it unchanged; only `dim`/`intermediate_size`
   double. Expect roughly a third of 0.6B's decode speed for noticeably better
   answers. **Confirmed:** the native engine now loads a 1.7B `.asmbin`
   (1,838,448,832 B, layer stride 53,494,784 B) with no source changes and
   produces coherent text — see
   [`data/qwen3-1.7b-native.md`](data/qwen3-1.7b-native.md). Its peak RSS is
   1.71 GiB versus 0.61 GiB for 0.6B.
2. **Qwen3-0.6B Q4_K_M (0.40 GB)** — for latency-critical paths. 44.8 tok/s on
   the CPU in `llama.cpp` here; the repo's own Q8_0 engine does ~30–34 tok/s.
3. **Qwen3-4B Q4_K_M (2.50 GB)** — if answer quality matters more than speed and
   you can live with 4K context. 36 layers and 32 Q heads, so it is the first
   size that exercises different loader shapes (still within `Q8_MAX_K`).
4. **Qwen3-4B-Instruct-2507** — the 2025-08 refresh, non-thinking only, 256K
   native context. Worth testing *if* 4B fits your budget; the family-level
   reasoning gains are real, but it does not change the RAM math.

**Avoid on this machine:** all MoE variants (Qwen3-30B-A3B, 235B-A22B,
Qwen3-Next-80B-A3B) — active-parameter count is irrelevant when you must hold all
resident weights in 6 GiB of shared DDR4; and Qwen3-VL, whose vision tower is
dead weight for a text-only CPU runtime.

**Generation caveat:** Qwen3 is a hybrid-reasoning family. Thinking mode spends
hundreds of tokens before answering, which on a 25–45 tok/s CPU is the difference
between usable and unusable. Prefer `/no_think` (or the 2507 non-thinking models)
for interactive CPU use, and remember the template expects the recommended
sampling (T=0.7/top_p=0.8 non-thinking, T=0.6/top_p=0.95 thinking; no greedy).

---

## 5. Measured baseline on this machine

Qwen3-0.6B Q8_0, 34-token prompt, `n=64`, this repo's assembly engine
(`scripts/bench-cpu-decode.sh`, raw data in `data/`):

| Threads | Median decode tok/s | Range |
|---:|---:|---|
| 1 | 16.45 | 16.27–16.69 |
| 2 | 25.73 | 16.90–26.92 |
| **4** | **34.09** | 23.04–35.78 |
| 6 | 31.84 | 27.99–32.65 |
| 8 | 30.20 | 27.23–34.03 |

**Use 4 threads.** That is the physical core count; 8 (SMT) is slower.

A methodological warning worth more than the numbers: an earlier sweep in this
same session reported 2 threads *beating* 4 and 8 by 3–4×. The cause was not the
CPU — it was the host being memory-starved (1.4 GiB free, heavy page cache). Once
RAM was free, scaling became clean and monotonic. **Always record free RAM
alongside a CPU benchmark**, or you will "discover" phantom regressions.

Cross-engine, same model, WSL CPU at 4 threads: this repo's assembly engine
(~30–34 tok/s) and `llama.cpp` `Q8_0` (33.8 tok/s) are within noise of each
other; `llama.cpp` at Q4_K_M reaches 44.8 tok/s. See
[`llamacpp-cpu-vs-gpu.md`](llamacpp-cpu-vs-gpu.md).

Observed end to end on this machine, Qwen3-0.6B **Q4_K_M** under `llama-cli` at
4 threads with the same prompt: **36.2 tok/s generation**, and the model chose
thinking mode unprompted — it emitted `[Start thinking]` and spent its 48-token
budget reasoning instead of answering. That is the quantisation win and the
thinking-mode trap from §4 visible in one run.

---

## 6. What this repo can actually consume

Two paths, very different constraints — pick the path before the model.

**Path A — natively in `build/asm-llm` (`.asmbin`).** The loader is Qwen3-specific
and Q8_0-only:

- tensor names must be exactly `q_proj`/`k_proj`/`v_proj`/`o_proj`,
  `gate_proj`/`up_proj`/`down_proj`, `*_layernorm`, `q_norm`, `k_norm`
  (`scripts/export_weights.py:283-301`);
- one shared `final_norm`, `embed_tokens` exactly `(vocab, dim)`, identical
  per-layer stride;
- **Q8_0 only** — block size 32, symmetric int8, per-row split
  (`export_weights.py:91`). There is no Q4 export path, and adding one means new
  matmul kernels, not just a format change.

So Path A today means: Qwen3 dense 0.6B/1.7B/4B at 613 MiB / ~1.83 GiB / ~4.28 GiB
respectively. **On a 15 GB disk the 1.7B Q8_0 export (~1.83 GiB) is the largest
sensible native artifact**; 4B at Q8_0 costs 4.28 GiB of disk plus 4 GiB of RAM
and will not fit in RAM anyway.

**Path B — `llama.cpp` (GGUF).** Handles Q4/IQ4 and every architecture above;
that is where the 0.40 GB and 1.11 GB Q4 files actually run. Because Path B is
already 1.75× faster on the same model at Q4, the pragmatic split is: keep
`asm-llm` as the zero-dependency Q8_0 reference and use `llama.cpp` for the
low-bit models that make CPU inference genuinely pleasant.

Anything outside plain Qwen3 dense — Gemma 3 (different norm/tensor layout),
Llama 3.x (different vocab/tokenizer, no QK-Norm), DeepSeek-R1-Distill (that is a
Qwen**2** architecture: no `q_norm`/`k_norm`, so the exporter rejects it) — is
**Path B only**.

---

## 7. Smaller and faster than 0.6B: what actually exists (Nov 2026)

The request was for models smaller or faster than Qwen3-0.6B. Both exist, but
**they are not automatically better**, and this section is where measurement beat
expectation. All of these were downloaded and benchmarked on this CPU.

### 7a. The current lineup (verified against the HF API)

Qwen3 dense bottoms out at 0.6B. The *2026* successors and sub-0.6B peers:

| Model | Params | Q4_K_M | Arch | Released |
|---|---:|---:|---|---|
| **Qwen3.5-0.8B** | 752M | 0.53 GB | `qwen3_5_text`, 24L, head_dim 256, 248K vocab, 262K ctx | 2026-02-28 |
| Qwen3.5-2B | — | — | `qwen3_5`, 24L | 2026-02-28 |
| **LFM2.5-350M** | 354M | 0.23 GB | `lfm2`, 16L (10 conv + 6 GQA), 32K ctx | 2026-03-31 |
| **LFM2.5-230M** (Base) | 230M | — | `lfm2`, 14L | 2026-06-16 |
| **Gemma 3 270M-it** | 268M | 0.25 GB | `gemma3`, 32K ctx | 2025 |
| **SmolLM2-360M-Instruct** | 362M | 0.27 GB | `llama`, 32L, 49K vocab | 2024 |
| **MiniCPM5-1B** | 1.08B | 0.69 GB | `llama`, 24L, head_dim 128 | 2026-05-21 |
| Qwen2.5-0.5B-Instruct | 630M | 0.49 GB | `qwen2` | 2024 |
| Granite 4.2-3B / 4.1-3B | 3B | — | `granite` | 2026-08 |
| LFM3-1.7B | 1.7B | — | `lfm3` | 2026 |

### 7b. Measured speed — size does not predict it

`llama-bench`, `pp512`/`tg128`, 4 threads, Q4_K_M, on this machine:

| Model | Decode tok/s | Prefill tok/s |
|---|---:|---:|
| Gemma 3 270M | **47.77** | 201.60 |
| LFM2.5-350M | **44.96** | 127.33 |
| LFM2-350M (older) | 63.05 | 138.52 |
| SmolLM2-360M | 35.75 | 69.42 |
| **Qwen3-0.6B (baseline)** | 34.51 | 86.99 |
| MiniCPM5-1B | 25.77 | 55.09 |
| Qwen2.5-0.5B | 23.37 | 59.04 |
| Qwen3.5-0.8B | 20.48 | 77.43 |

Two counter-intuitive results worth knowing before you go shopping by parameter
count: **Qwen2.5-0.5B is slower than Qwen3-0.6B** despite being nominally
smaller, and **Qwen3.5-0.8B is the slowest model in the whole set** because its
24 layers use `head_dim = 256` plus a 248K vocabulary — more bytes moved per
token than its parameter count implies. What matters is bytes-per-token and
kernel efficiency, not the headline size.

### 7c. Measured quality — and why this matters more

10-question exact-match battery (`scripts/eval-small-models.sh`, raw data in
`data/eval-lfm25-vs-qwen3.tsv`), greedy, `/no_think`:

| Model | Score |
|---|---:|
| SmolLM2-360M | **6/10** |
| Qwen3-0.6B | 5/10 |
| LFM2.5-350M | 4–5/10 (varies between runs) |
| Gemma 3 270M | 4/10 |

All of them fail the same things: multi-step arithmetic, leap-year days, and
basic ocean/geography recall. **LFM2.5-350M is not smarter than Qwen3-0.6B on
this evidence**, despite the vendor's strong benchmark table — see
[`lfm2-350m-assessment.md`](lfm2-350m-assessment.md) for the full analysis,
including the fact that it answered "Canberra" correctly one minute and "Sydney"
the next. Gemma 3 270M is the fastest and the weakest.

**So the honest recommendation for "smaller or faster than 0.6B" is:**

- **LFM2.5-350M** — pick it for instruction-following, JSON/structured output,
  tool calls, classification and routing. That is what its published benchmarks
  actually support (IFEval 76.96, BFCLv3 44.11) and it is fast (45 tok/s,
  216 MiB). Do not use it for facts, maths or code.
- **Gemma 3 270M** — only when prefill latency dominates (202 tok/s prefill) and
  the task is trivial. It is the least accurate model tested.
- **SmolLM2-360M** — scored highest here, cheap, but slow for its size and
  `llama`-arch only.
- **Stay on Qwen3-0.6B** if you want one general-purpose model: it is the best
  compromise and it is the only one of these the repo's assembly engine can run.
- **Go up, not down, for quality.** None of these sub-0.6B models is a general
  assistant. If answers matter, Qwen3-1.7B Q4_K_M (1.11 GB) is the move.

**None of the sub-0.6B options can run on `build/asm-llm`**: they are `lfm2`,
`gemma3`, `llama`, `qwen2` or `qwen3_5` architectures, not plain Qwen3. They need
`llama.cpp`.

---

## 8. Recommended plan

1. **Free the RAM and record it** with every benchmark; treat 4 threads as the
   default and 6 GiB as a hard ceiling. An earlier sweep in this session produced
   inverted thread scaling purely because the host was memory-starved.
2. **Keep Qwen3-0.6B Q8_0 as the native reference** and Qwen3-0.6B Q4_K_M as the
   latency-critical driver in `llama.cpp` (36.0 tok/s, 0.40 GB). It is the only
   family the assembly engine runs natively at comfortable speed.
3. **Add LFM2.5-350M Q4_K_M for bounded structured work** (JSON, extraction, tool
   calls, classification): 45 tok/s from 216 MiB, and its published IFEval/BFCL
   scores are the reason to pick it — not its factual accuracy, which is poor.
4. **Adopt Qwen3-1.7B Q4_K_M for quality-sensitive work — measured, not assumed.**
   It scored **9/10 vs 0.6B's 5/10** at 10.7 tok/s (1.11 GB). That +4 gap clears
   the pre-declared adoption bar (+2 points and ≥5 tok/s). Use 0.6B for a fast
   chat loop, 1.7B when being right matters.
5. **1.7B native export — done.** `models/qwen3-1.7b-q8_0.asmbin` exists
   (1,838,448,832 B) and runs on the unmodified `build/asm-llm`; see
   [`data/qwen3-1.7b-native.md`](data/qwen3-1.7b-native.md). Note `Qwen/Qwen3-1.7B`
   ships as two BF16 shards, so a merge step was needed before export.
6. **Only then** consider Q4 support in `asm-llm`, and only with a measured
   justification: the CPU is bandwidth-bound, so a Q4 kernel is the one change
   that could plausibly buy 1.5–1.8× on the native path.
7. **Skip 8B and MoE entirely** on this machine, and keep GPU work in `plan.md`
   separate — measured, the Vega 8 wins on prefill but loses to the CPU on
   decode at Q4 and on long answers, so it is not the lever for CPU-only use.
8. **Qwen3.8 and Qwen4 are out of reach** on this hardware; the gated plan for
   testing them (including what has to change first) is
   [`future-qwen38-qwen4.md`](future-qwen38-qwen4.md).

### What would change these conclusions

- If you need **long-prompt throughput** (RAG, document QA), re-weigh the GPU:
  it was 4.1× faster at prefill, which is a real and repeatable win even though
  decode is not.
- If a **Q8_0 KV cache or larger context** becomes necessary, the 4B ceiling
  tightens to 1.7B; re-run the fit rule in §2.
- If any **sub-0.6B model's quality claims** matter to you, run
  `scripts/eval-small-models.sh` yourself. The vendor table and my battery
  disagreed sharply for LFM2.5-350M, and a 10-question battery is still small —
  extend it before making a production decision.
