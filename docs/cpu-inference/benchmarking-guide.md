# How long benchmarking takes, concurrency, and official benchmarks

Written 2026-11-27. Durations below are **measured on this machine** with `time`,
not estimated. They are the wall-clock cost of the scripts that produced the
numbers in the other reports.

## 1. How long each benchmark actually takes

| Benchmark | Invocation | Measured wall clock | What you get |
|---|---|---:|---|
| Native single run | `asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "<25-tok prompt>" -n 64 -t 4` | **~2.5 s** (0.97 s prefill + 1.48 s decode) | 1 prefill + 1 decode number |
| Native thread sweep | `scripts/bench-cpu-decode.sh` (default: 6 thread-counts × 3 reps, 64 tok/run) | **44.7 s** | median/min/max per thread-count for 0.6B Q8_0 |
| llama.cpp short profile | `llama-bench -p 512 -n 128 -r 3 -o md` (0.6B Q4_K_M) | **~4 s** | pp512 + tg128, mean ± sd |
| llama.cpp long profile | `llama-bench -p 2048 -n 64 -r 2 -o md` (0.6B Q4_K_M) | **~9 s** | pp2048 + tg64 |
| 10-question QA battery | `scripts/eval-small-models.sh <dir> model.gguf` (one `llama-cli` per question) | **~30–90 s per model** (model-size dependent; 10 separate process launches) | 10 exact-match rows |

Rule of thumb: **cost scales with tokens processed, not with model count.**
A 1.7B run is ~3.4× slower per token than 0.6B, and a 4B would be ~7×. The
wall clocks above are for the 0.6B; multiply accordingly.

### Worked example — full 0.6B vs 1.7B comparison

What the clean-host measurement in `data/qwen3-1.7b-report.md` actually cost:

- native 0.6B + 1.7B, 3 reps each: ~1 minute
- llama.cpp Q4_K_M, both models, both profiles: ~2–3 minutes
- QA battery, both models: ~2–4 minutes
- **Total: roughly 5–8 minutes of compute**, plus disk reads for page-cache warm-up.

That is cheap. The expensive part of this whole investigation was never the
benchmarks — it was *downloading* models (the 1.7B BF16 export) and *re-running*
measurements that had been contaminated (see §3).

## 2. Can benchmarking run concurrently? No — and this is the single most important rule

**Two benchmarks running at the same time invalidate each other on this machine.**
This is not a theoretical concern; it happened three times in one session:

1. A thread sweep taken under memory pressure showed *inverted* scaling
   (8 threads "slower" than 4) — purely a RAM artifact. When re-run on an idle
   host the same sweep is monotonic: 1T 17.8 → 2T 29.3 → 3T 30.9 → 4T 32.6 →
   6T 37.1 → 8T 37.1 tok/s (348% CPU, i.e. 4 physical cores saturating).
2. The Windows GPU rerun read 13.46 tok/s for a control that measures 36.0 on a
   quiet host, because a 4 GB export was running concurrently. Every rate in
   that table was depressed ~2–3×.
3. The first 1.7B native numbers (4.16 tok/s) were taken while the exporter was
   still flushing; clean re-measurement gives 9.42 tok/s.

Why it is so severe here: the box has 4 physical cores and 6 GiB RAM. Two
benchmarks competing for those 4 cores halve each other's throughput, and two
models at once evict each other's pages.

### What *can* run in parallel

| Combination | Safe? | Why |
|---|---|---|
| Benchmark + benchmark | **Never** | Both are CPU/memory-bound; they corrupt each other's numbers |
| Benchmark + download | Safe-ish | Network is not the bottleneck; but the download may thrash page cache on a 6 GiB box — re-warm before measuring |
| Download + download | Yes | Independent; watch disk (only ~15 GB on C: is real) |
| QA battery questions for *one* model, in parallel | No | Same machine, same problem |
| Benchmark on an **idle** host, serially | **Yes — this is the method** | |

### The protocol that avoids wasted re-runs

1. Check idle first: `uptime` (load avg < 0.2) and `free -m` (available > 2 GiB).
2. Warm the page cache: read the model file once (`cat model > /dev/null`).
3. Run **one** benchmark at a time, no background jobs.
4. Record `uptime` + `free -m` in the same output file as the numbers.
5. Re-run a known control (0.6B Q4_K_M tg128 should read ~36 tok/s) before
   trusting any new number. If the control is off by >20%, the host is busy —
   discard and wait.

A measurement you have to throw away costs more than the idle wait would have.

## 3. Improving the benchmarks to use official ones

Current state: **throughput is already official** (`llama-bench` is llama.cpp's
own tool, and `llama-perplexity` ships in the same build). **Quality is not** —
the 10-question exact-match battery is a hand-rolled probe, good for catching
obvious breakage but far too small and too idiosyncratic to rank models.

### 3a. Official harnesses available in this repo's llama.cpp build

`build/llama.cpp-bin/llama-b12816-bin-ubuntu-x64/` already contains:

| Tool | Use |
|---|---|
| `llama-bench` | Throughput: pp / tg at fixed prompt sizes, mean ± sd. This is what we used. |
| `llama-perplexity` | Perplexity on a text file — a cheap, reproducible quality proxy. |
| `llama-batched-bench` | Batched throughput (many concurrent sequences), if you ever want server-style numbers. |

Nothing needs downloading to use these; they are in the build we already have.

### 3b. Recommended official-quality upgrade path

In order of value per hour:

1. **Perplexity on a fixed corpus** (`llama-perplexity`). Deterministic, runs in
   ~1 minute per model, and gives a comparable number across all models
   regardless of chat-template quirks. Use a fixed wikitext-style file, fixed
   `-c 2048`, `-t 4`. Caveat already observed in this session: LFM2's ragged
   chunking produced nonsense PPL (2778 vs Qwen3's 22.7) despite coherent text,
   so treat perplexity as a *relative* signal within one architecture family,
   not across families.
2. **A standard small benchmark set via `llama-bench`'s siblings or lm-eval-harness.**
   The established small-model suites are **MMLU / MMLU-Pro, ARC, HellaSwag,
   Winogrande, GSM8K, IFEval, BFCL**. For a 0.5–4B CPU model the realistic subset
   is the multiple-choice ones (MMLU-Pro, ARC, HellaSwag) plus GSM8K.
   `lm-evaluation-harness` supports GGUF models through the HuggingFace backend
   and is the de-facto standard.
3. **Vendor-published numbers, clearly labelled as such.** The model cards carry
   MMLU-Pro / IFEval / BFCL scores measured on the vendor's hardware at BF16.
   Those are not comparable to a 6 GiB CPU run, but they are the only
   apples-to-apples way to compare architecture families. Always cite them as
   vendor numbers, never as local measurements.
4. **Keep the 10-question battery as a smoke test only.** Its job is "does this
   model answer at all on this box, in this format" — and it is excellent at
   that (it caught the 1.7B word-problem truncation). It must not be used as a
   ranking metric.

### 3c. What an official-quality run would look like here

Per model, on an idle host, serial:

```sh
B=build/llama.cpp-bin/llama-b12816-bin-ubuntu-x64
uptime; free -m                                   # prove the host is idle
cat models/gguf/MODEL.gguf > /dev/null            # warm page cache
LD_LIBRARY_PATH=$B $B/llama-bench -m models/gguf/MODEL.gguf \
    -p 512 -n 128 -t 4 -r 3 -o md                 # throughput (official)
LD_LIBRARY_PATH=$B $B/llama-perplexity -m models/gguf/MODEL.gguf \
    -f data/wikitext-small.txt -c 2048 -t 4       # quality proxy (official)
scripts/eval-small-models.sh "$PWD/$B" models/gguf/MODEL.gguf   # smoke test
```

Expected wall clock per model: **~2–4 minutes** for 0.6B, ~8–12 minutes for 1.7B.
A 10-model sweep at that rate is roughly an hour of unattended compute — which is
fine, provided it runs *serially on an idle host* and nothing else uses the box.

## 4. One correction this measurement forced

The early claim "8 threads is slower; 4 is optimal" does **not** survive a clean
re-run. With an idle host the native sweep is monotonic and saturates at ~37
tok/s for both 6 and 8 threads (348% CPU = 4 physical cores + SMT helping
nothing further). The correct statement is: **4 threads is sufficient; more does
not help, and under memory pressure extra threads make things worse.** The
recommendation (use 4) stands, but for the right reason.

## 5. `run_benchmark` budget allocator (MCP, 2026-12-12)

`mcp-servers/bench-analysis/server.py` `run_benchmark` (default 120 s/model)
allocates the budget up front instead of letting each component size itself
from whatever time remains: perplexity reserves 15 s (measured 8.7-11.9 s on
the 32KB slice) and the smoke battery reserves 60 s, llama-bench gets the
remainder split adaptively across thread counts (2,4,8), and a 3 s margin is
held back. A component that cannot fit its reserve is `SKIP_BUDGET` before
it starts — `TIMEOUT` now means it overran its allocated share. The smoke
battery is **opt-in** (`include_smoke=True`) because its honest 60 s reserve
does not fit the 120 s default profile alongside 2,4,8 threads; if you need
all three components at once, raise `budget_s` (≥ ~180-210 s). `run_benchmark`
also refuses to start when the 1-minute load average is ≥ 0.2 (override with
`allow_loaded=True`, recorded in the payload) — a benchmark under load
measures the load, not the model.
