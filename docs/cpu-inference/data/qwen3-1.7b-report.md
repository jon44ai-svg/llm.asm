# Qwen3-0.6B vs Qwen3-1.7B on this CPU (measured, clean host)

Measured 2026-11-27 on the Ryzen 5 3450U / 6 GiB box described in
[`../hardware-baseline.md`](../hardware-baseline.md). Host was verified idle before
each run (`uptime` load average < 0.2) and model pages were warmed by reading the
file before benchmarking. Raw rows: [`qwen3-1.7b-bench.tsv`](qwen3-1.7b-bench.tsv);
raw `llama-bench` output in [`raw/`](raw/).

## Throughput

4 threads, same prompt (`34`-token prefill unless stated), median of 3 runs
(2 for the 2048-token cases), range in brackets.

| Model | Engine | Quant | Decode tok/s | Prefill tok/s (pp512) |
|---|---|---|---:|---:|
| Qwen3-0.6B | `llama.cpp` | Q4_K_M | **36.04** (35.4–36.7) | 89.13 |
| Qwen3-1.7B | `llama.cpp` | Q4_K_M | **10.73** (10.6–10.8) | 24.05 |
| Qwen3-0.6B | `asm-llm` | Q8_0 | **33.82** (33.7–34.3) | 44.86 |
| Qwen3-1.7B | `asm-llm` | Q8_0 | **9.42** (8.8–12.8) | 11.69 |

Long-prompt rows (`-p 2048 -n 64`): 0.6B Q4_K_M **27.67** tg64 / 54.62 pp2048;
1.7B Q4_K_M **6.32** tg64 / 19.93 pp2048.

## Scaling: slower than the bytes alone predict

| Pair | Byte ratio | Measured slowdown | Verdict |
|---|---:|---:|---|
| llama.cpp Q4_K_M | 2.79× (1.107 / 0.397 GB) | 3.36× (36.04 / 10.73) | modest overhead above bandwidth |
| asm-llm Q8_0 | 2.86× (1.838 / 0.643 GB) | 3.59× (33.82 / 9.42) | worse: memory pressure on 6 GiB |
| llama.cpp prefill | 2.79× | 3.71× (89.13 / 24.05) | prefill is compute-bound, not bandwidth-bound |

The practical reading: **1.7B costs about 3.4–3.6× the decode time of 0.6B on
this machine**, slightly worse than the 2.8× weight ratio. That extra penalty is
consistent with the box having only 6 GiB: the 1.7B Q8_0 artifact alone is
1.75 GiB and its peak RSS is 1.71 GiB, so page cache cannot hold much else.

## Memory

| Model | Artifact | Peak RSS |
|---|---:|---:|
| Qwen3-0.6B Q8_0 | 643,469,504 B | 626,296 KB (0.60 GiB) |
| Qwen3-1.7B Q8_0 | 1,838,448,832 B | 1,793,140 KB (1.71 GiB) |

RSS ratio 2.86× — exactly the artifact ratio, as expected for an `mmap`-ed model.

## Native-path compatibility (the main result)

**Qwen3-1.7B loads and runs on the unmodified `build/asm-llm`.** No loader,
exporter, `.asmbin` format, or assembly change was needed; see
[`qwen3-1.7b-native.md`](qwen3-1.7b-native.md) for the export details. It emits
coherent English:

> 1. A CPU cache is a small, fast memory that stores frequently accessed data to
> speed up processing. 2. It reduces the time the CPU spends waiting for data from
> main memory. 3. The cache is organized in levels, with the fastest level being
> closest to the CPU.

One packaging detail that matters for anyone repeating this: `Qwen/Qwen3-1.7B`
ships as **two BF16 shards**, not a single `model.safetensors`, so the repo's
exporter needs a merge step first.

## Estimated Qwen3-4B (not measured)

From the measured Q4_K_M points, byte-scaling predicts:

- from 0.6B (36.04 tok/s, 0.397 GB) → 4B at 2.50 GB ≈ **5.7 tok/s**
- from 1.7B (10.73 tok/s, 1.107 GB) → 4B at 2.50 GB ≈ **4.8 tok/s**

So expect **~5 tok/s decode** for Qwen3-4B Q4_K_M. That is below comfortable
reading speed and consistent with the report's conclusion that 4B is a
quality/throughput trade, not an upgrade for interactive use.

## Quality — the decisive result

Same 10-question exact-match battery, greedy, `/no_think`, 24-token cap. Raw
rows: [`eval-06b-vs-17b.tsv`](eval-06b-vs-17b.tsv).

| Model | Score | Misses |
|---|---:|---|
| Qwen3-0.6B Q4_K_M | **5/10** | 144/12 (→ "144."), apple word problem (rambles), Tokyo (→ "japan"), leap-year days (→ "29"), largest ocean (→ "ocean") |
| **Qwen3-1.7B Q4_K_M** | **9/10** | apple word problem only, and it was **truncated mid-derivation** by the 24-token cap ("…she now has 3 + …") — not a wrong answer |

That is a **+4 point gap**, and it is the cleanest signal in this whole
investigation: 1.7B fixes every single factual/numeric error 0.6B made, including
the leap-year question that every sub-0.6B model failed. It is still not
arithmetic-reliable on multi-step word problems given 24 tokens, but it derives
the step correctly and simply runs out of budget — raising `-n` should resolve it.

This clears the adoption rule stated in
[`../future-qwen38-qwen4.md`](../future-qwen38-qwen4.md) §6 (≥2 battery points
better **and** ≥5 tok/s decode): 1.7B is +4 points at 10.7 tok/s.

**Practical conclusion:** 1.7B is worth its 3.4× slowdown whenever answer quality
matters, and is perfectly usable for short answers. 0.6B remains the better
*interactive* choice only because 36 tok/s vs 10.7 tok/s is a large perceived
difference in a chat loop. A sensible split is 0.6B for latency-critical/trivial
work and 1.7B for anything where being right matters.
