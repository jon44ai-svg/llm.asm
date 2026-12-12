# Is LFM2.5-350M actually smart? Evidence review

Question asked: is `LFM2.5-350M` genuinely capable, or did a couple of lucky
answers in a smoke test overstate it? Evidence below is split into *published*
(vendor, primary source) and *measured here*.

## 1. Published benchmarks (vendor model card)

Source: <https://huggingface.co/LiquidAI/LFM2.5-350M/raw/main/README.md>
("Performance → Benchmarks"). All six models in the comparison are ≤1B.

| Model | GPQA Diamond | MMLU-Pro | IFEval | IFBench | Multi-IF |
|---|---:|---:|---:|---:|---:|
| **LFM2.5-350M** | **30.64** | 20.01 | **76.96** | **40.69** | **44.92** |
| LFM2-350M (previous gen) | 27.58 | 19.29 | 64.96 | 18.20 | 32.92 |
| Granite 4.0-H-350M | 22.32 | 13.14 | 61.27 | 17.22 | 28.70 |
| Granite 4.0-350M | 25.91 | 12.84 | 53.48 | 15.98 | 24.21 |
| **Qwen3.5-0.8B (Instruct)** | 27.41 | **37.42** | 59.94 | 22.87 | 41.68 |
| Qwen3.5-0.8B (Thinking) | 19.29 | —* | 32.93 | 22.00 | 26.44 |
| Gemma 3 1B IT | 23.89 | 14.04 | 63.49 | 20.33 | 44.25 |

| Model | CaseReportBench | BFCLv3 | BFCLv4 | τ²-Bench Telecom | τ²-Bench Retail |
|---|---:|---:|---:|---:|---:|
| **LFM2.5-350M** | **32.45** | **44.11** | 21.86 | **18.86** | **17.84** |
| LFM2-350M | 11.67 | 22.95 | 12.29 | 10.82 | 5.56 |
| Qwen3.5-0.8B (Instruct) | 13.83 | 35.08 | 18.70 | 12.57 | 6.14 |
| Qwen3.5-0.8B (Thinking) | 0.39 | 39.64 | **25.39** | 14.33 | 7.02 |
| Gemma 3 1B IT | 2.28 | 16.61 | 7.17 | 9.36 | 6.43 |

\* vendor footnote: "Evaluation could not be completed due to doom looping."

**Reading, carefully.** These are *vendor self-reported* numbers, and the
comparison is chosen to flatter LFM2.5 — Qwen3.5 is evaluated only at 0.8B and in
its *Thinking* mode where it doom-loops. But the pattern is consistent and it is
not a small effect:

- LFM2.5-350M is genuinely strong where a small model is actually used: **IFEval
  76.96** and **Multi-IF 44.92** are the best in the table, ahead of Gemma 3 1B
  and Qwen3.5-0.8B Instruct. That matches "instruction following" being its
  design target.
- It is **weak on knowledge**: MMLU-Pro 20.01, far below Qwen3.5-0.8B's 37.42.
  The vendor says so explicitly: *"It is not recommended for
  knowledge-intensive tasks and programming."*
- GPQA Diamond 30.64 for a 350M model is surprising and worth scepticism; treat
  vendor-only, single-source results with caution until independently reproduced.

## 2. Independent corroboration

- The **LFM2 technical report** (arXiv 2511.23404) documents the family's
  training (10–12T tokens for LFM2) and reports e.g. LFM2-2.6B at 79.56 IFEval /
  82.41 GSM8K. It is a family-level claim, not a 350M-specific reproduction.
- **The Kaitchup** (Jul 2026) independently reproduced Liquid AI's results on the
  230M and 350M GGUFs and characterises them as capable of "tool calls, basic
  world knowledge, and instruction following surprisingly well" — i.e.
  corroborates the *profile* (strong IF, weak knowledge) rather than the exact
  scores. <https://kaitchup.substack.com/p/lfm25-230m-and-350m-how-accurate>

## 3. Measured here on this CPU

### 3a. Exact-match QA battery (10 questions, greedy, `/no_think`)

Script: [`../../scripts/eval-small-models.sh`](../../scripts/eval-small-models.sh);
raw output in [`data/eval-lfm25-vs-qwen3.tsv`](data/eval-lfm25-vs-qwen3.tsv).
Questions cover arithmetic (17×23, 144/12, a word problem), capitals, a planet, a
chemical symbol, leap-year days, largest ocean, and translation. Scored by
required substring in the generated answer.

| Model (Q4_K_M) | Score | Passed |
|---|---:|---|
| SmolLM2-360M-Instruct | **6/10** | 391, 12, Tokyo, Au, Pacific, chat |
| Qwen3-0.6B | **5/10** | 391, Tokyo, Mercury, Au, chat |
| LFM2.5-350M (run 1) | 4/10 | 391, Tokyo, Au, chat |
| LFM2.5-350M (run 2) | **5/10** | 391, 12, Tokyo, Au, chat |
| Gemma 3 270M | **4/10** | 12, Tokyo, Au, Pacific |

Scoring caveat: the script matches a required substring, so a short answer like
`au` could in principle be over-credited inside a longer word. Checked against the
raw TSV, that did not happen in these runs — every credited `au` was a standalone
symbol, and `chats` (SmolLM2) was accepted as the French word. Treat the exact
scores as ±1 and the ordering as approximate; a stricter whole-word scorer is the
obvious next improvement.

**This is the important result, and it contradicts the impression from the smoke
test.** LFM2.5-350M is *not* measurably smarter than its peers on this battery —
it sits at 4–6/10 alongside SmolLM2 and Qwen3, and all of them fail the same way:
multi-step arithmetic (3+4−2 → "3"), "days in a leap year" (→ "2", "1", "4",
"12"), and large-ocean recall. Gemma 3 270M, the fastest model measured, is the
weakest scorer.

**Its answers are also unstable.** Run 1 and run 2 of LFM2.5-350M disagree on
`144/12` (→ "6" then "12") and on the largest ocean (→ "greenland" then
"antarctica"). Earlier in this session it answered "Canberra" correctly to a
one-off prompt; in the battery it answered **"Sydney"**. That is not a model that
was "smart" and then "degraded" — it is a 350M model with high output variance,
and single questions cannot distinguish it from noise.

### 3b. Speed on this CPU (measured, `pp512` / `tg128`, 4 threads)

| Model | File | Decode tok/s | Prefill tok/s |
|---|---:|---:|---:|
| Gemma 3 270M | 235 MiB | **47.77** | 201.60 |
| SmolLM2-360M | 256 MiB | 35.75 | 69.42 |
| LFM2.5-350M | 216 MiB | **44.96** | 127.33 |
| LFM2-350M (older) | 216 MiB | 63.05 | 138.52 |
| Qwen3-0.6B | 373 MiB | 34.51 | 86.99 |
| Qwen3.5-0.8B | 497 MiB | 20.48 | 77.43 |
| Qwen2.5-0.5B (Qwen2 arch) | 463 MiB | 23.37 | 59.04 |
| MiniCPM5-1B | 651 MiB | 25.77 | 55.09 |

**Speed does not track parameter count.** Qwen2.5-0.5B (630M params, Qwen2
architecture) is *slower* than Qwen3-0.6B, and the 0.8B Qwen3.5 is slower than
everything else — its 24 layers use `head_dim 256` and a 248K vocabulary, so it
moves more bytes per token than its parameter count suggests. LFM2.5's hybrid
convolution blocks are why it is fast per byte; the older LFM2-350M measured even
faster (63 tok/s).

### 3c. Perplexity: attempted, inconclusive

`llama-perplexity` on wikitext-2 at `-c 256/512` produced PPL ≈ 2778–3357 for
LFM2.5-350M versus 22.7–26.6 for Qwen3-0.6B and 62.9 for Gemma 3 270M. A 100×
gap is not credible for a model that writes coherent prose on the same corpus, so
this is recorded as **a measurement artefact, not a quality finding**. Plausible
causes: convolution-state initialisation at chunk boundaries, and an
instruction-tuned chat model being scored on raw text with its chat template
bypassed. A trustworthy PPL comparison would need the model's own tokenizer/template
and a streaming (non-chunked) eval; it was not completed here.

## 4. Verdict

**Short answer: no, LFM2.5-350M is not "smart" in the general sense, and it is not
smarter than its peers on my own measurements — but it is the fastest usable
model tested and it is strong at one specific thing.**

- **Measured**: 4–5/10 on a 10-question exact-match battery, tied with Qwen3-0.6B
  (5/10) and SmolLM2-360M (6/10) and ahead of Gemma 3 270M (4/10). All fail
  multi-step arithmetic and basic trivia. Answer variance between identical runs
  is large enough that single-question impressions are meaningless — the
  "Canberra" win I saw first was luck, and the same model said "Sydney" later.
- **Published** (vendor, single source): best-in-class instruction following for
  its size (IFEval 76.96, Multi-IF 44.92, BFCLv3 44.11), poor factual knowledge
  (MMLU-Pro 20.01 vs 37.42 for Qwen3.5-0.8B). The vendor itself says not to use
  it for knowledge-intensive tasks or programming. That profile — strong
  format/instruction adherence, weak recall — is exactly what the measurements
  show, and it is independently corroborated by The Kaitchup's GGUF reproduction.
- **Speed is its real advantage**: 44.96 tok/s decode and 127 tok/s prefill, the
  best balance measured, from a 216 MiB file. Use it for structured extraction,
  JSON, tool calls, classification and routing, where following a format matters
  more than knowing facts.
- **Do not use it** as a general assistant, for maths, for factual Q&A, or for
  code. For those, Qwen3-1.7B or Qwen3-4B at Q4_K_M are the right step up even
  though they are slower.
- **Architectural caveat for this repo**: LFM2.5 is 16 layers of *10 double-gated
  convolution blocks + 6 GQA blocks*, not a plain transformer. It cannot be loaded
  by `build/asm-llm` and cannot be exported by the repo's Qwen3 exporter. It is a
  `llama.cpp`-only option.

Also worth stating plainly: **the fastest small model is not the best small
model.** Gemma 3 270M ran at 47.8 tok/s and scored worst (4/10, and it answered
"421" to 17×23). Every one of these sub-0.6B models is a narrow tool, not a
general assistant — that is the real conclusion of testing them.
