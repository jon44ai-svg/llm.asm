# CPU inference: choosing models for consumer hardware

How to choose quantized (GGUF) LLMs that are new, high quality, and fast on
**CPU-only** consumer hardware, with the whole procedure applied to this
machine and this repository.

Start here: **[choosing-cpu-models.md](choosing-cpu-models.md)** — the method,
the Qwen3 shortlist, and the recommended plan.

| File | What it is |
|---|---|
| [choosing-cpu-models.md](choosing-cpu-models.md) | The report: budget math, selection procedure, Qwen3 shortlist, sub-0.6B landscape, what this repo can consume, recommendations |
| [hardware-baseline.md](hardware-baseline.md) | Measured facts about this machine: CPU topology, cache, RAM, real disk, GPU visibility, and what the exporter accepts |
| [sources.md](sources.md) | Cited primary-source data: Qwen3 architecture table, GGUF sizes per provider/quant, release dates, peer models, llama.cpp quant/thread guidance |
| [llamacpp-cpu-vs-gpu.md](llamacpp-cpu-vs-gpu.md) | Measured `llama.cpp` CPU vs Vega 8 GPU on this machine, plus the cross-engine comparison |
| [windows-realistic-speeds.md](windows-realistic-speeds.md) | What speeds you actually see in conversation-shaped workloads, with wall-clock turn times |
| [lfm2-350m-assessment.md](lfm2-350m-assessment.md) | Deep-dive: is LFM2.5-350M actually smart? Published benchmarks vs a measured QA battery |
| [cleanup-candidates.md](cleanup-candidates.md) | Exact paths/sizes of redundant archives and models that could be removed — recorded only, nothing deleted |
| [future-qwen38-qwen4.md](future-qwen38-qwen4.md) | Gated future plan for testing Qwen3.8 and Qwen4 variants, with hardware gates and trigger conditions |
| [finetuning-and-asmbin.md](finetuning-and-asmbin.md) | Can LFM2.5 be fine-tuned/distilled? Which models can become `.asmbin`? What more storage unlocks |
| [benchmarking-guide.md](benchmarking-guide.md) | Measured benchmark durations, why benchmarks must never run concurrently here, and how to upgrade to official harnesses |
| [llmasm-extension-plan.md](llmasm-extension-plan.md) | Where Qwen3-only assumptions live (A–H), candidate models in priority order, implementation sketch, export timings, and the runtime-vs-code bottleneck table |
| [handoff-2026-12-12.md](handoff-2026-12-12.md) | Fresh-agent handoff (2026-12-12): workstream partition, in-flight state, what exists by path, headline measured facts, standing preferences, suggested skills |
| [requests-log.md](requests-log.md) | Durable user-request/decision log: dated verbatim intents, corrections, and standing preferences — append, don't rewrite |
| [subagent-sandbox-plan-2026-12-20.md](subagent-sandbox-plan-2026-12-20.md) | Sandbox policy: capabilities, fail-closed recovery, helpers, and acceptance tests |
| [sandbox-worker-brief.md](sandbox-worker-brief.md) | Pin workspace, stay sandboxed, use helpers, no `all` recovery |
| [data/](data/) | Raw benchmark TSVs and the QA-battery results |

Scripts: `scripts/bench-cpu-decode.sh` (this repo's assembly engine),
`scripts/eval-small-models.sh` (10-question exact-match model comparison).

## Headline conclusions

- CPU decode is **memory-bandwidth-bound**: choose by bytes, not by FLOPs.
  Quantisation is a near-linear speed lever (44.8 vs 25.6 tok/s, Q4_K_M vs Q8_0
  on the same model here).
- On 6 GiB RAM the ceiling is **≤4B at Q4**, and 1.7B is the comfortable pick.
  8B and every MoE variant are out.
- Use **4 threads** (physical cores). More threads do not help once RAM is the
  limit, and an earlier "8 threads is slower" reading was a memory-pressure
  artifact — see [benchmarking-guide.md](benchmarking-guide.md) §4.
- The Vega 8 GPU buys only ~37% at Q8_0 and **loses** at Q4_K_M / Q4 / long
  answers, because it shares DDR4 and has no matrix cores. CPU-only is right.
- **Quant > device; the GPU wins prefill only.** Q4_K_M beats Q8_0 ~1.75× on CPU and
  beats Vega 8 offload on decode; measured prefill is 133 tok/s GPU vs 64 tok/s CPU.
- **Smaller is not smarter.** Measured on a 10-question battery, every sub-0.6B
  model scored 4–6/10 — no better than Qwen3-0.6B. LFM2.5-350M is the fastest
  usable model but is weak on facts and maths; Gemma 3 270M is fastest overall
  and least accurate. See [lfm2-350m-assessment.md](lfm2-350m-assessment.md).
- **1.7B is the quality step, and it is a big one.** Qwen3-1.7B Q4_K_M scored
  **9/10** on the QA battery against 0.6B's **5/10**, while decoding at
  **10.7 tok/s** vs 36.0 (3.4× slower for 2.8× the bytes). The native 1.7B
  `.asmbin` runs at 9.4 tok/s with 1.71 GiB RSS, loaded with no source changes.
  Details: [data/qwen3-1.7b-report.md](data/qwen3-1.7b-report.md).
- **Qwen3.8 / Qwen4 do not fit.** The smallest Qwen3.8-27B quant is 6.19 GB, and
  Qwen4-35B-A3B has no runnable GGUF yet. Gated plan:
  [future-qwen38-qwen4.md](future-qwen38-qwen4.md).
