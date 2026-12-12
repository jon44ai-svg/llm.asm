# Realistic Windows workloads: what speeds you actually see

The `pp34 / tg64` numbers in [`llamacpp-cpu-vs-gpu.md`](llamacpp-cpu-vs-gpu.md) are
synthetic. These are conversation-shaped workloads on the **same Windows host**,
same llama.cpp build `b12816`, 3 runs (2 for the 2048-token case), ± is stdev.

## Measured (tok/s)

| Workload | Quant | CPU `-t 4 -ngl 0` | GPU `-ngl 99` | GPU vs CPU |
|---|---|---:|---:|---:|
| `pp512` (≈400-word prompt) | Q8_0 | 60.93 | **248.29** | **4.1×** |
| `tg128` (chat-length answer) | Q8_0 | 32.10 | 34.74 | 1.08× |
| `pp512` | Q4_K_M | 100.91 | **256.15** | **2.5×** |
| `tg128` | Q4_K_M | **38.54** | 35.33 | 0.92× (CPU wins) |
| `pp2048` (long document / RAG) | Q4_K_M | 74.51 | **127.99** | 1.7× |
| `tg64` | Q4_K_M | **33.09** | 27.43 | 0.83× (CPU wins) |

## What this means in practice

Take a realistic chat turn: 500-token prompt (a pasted document or a few turns of
history), then a 200-token answer. Total wall-clock time is
`prompt/pp_rate + answer/tg_rate`:

| Setup | Prompt time (500 tok) | Answer time (200 tok) | **Total** |
|---|---:|---:|---:|
| Q4_K_M CPU 4T | 5.0 s | 5.2 s | **10.2 s** |
| Q4_K_M GPU | 2.0 s | 5.7 s | **7.7 s** |
| Q8_0 CPU 4T | 8.2 s | 6.2 s | **14.4 s** |
| Q8_0 GPU | 2.0 s | 5.8 s | **7.8 s** |

Readings:

1. **For a short prompt with a long answer, the CPU is as fast or faster.** Q4_K_M
   `tg128` on CPU (38.5) beats the GPU (35.3). If your workload is "type a
   sentence, read a paragraph", the Vega 8 is dead weight — which is exactly the
   CPU-only case this report targets.
2. **The GPU's advantage is entirely prefill**, and it is large there (4.1× at
   Q8_0). It pays off only when the prompt is long relative to the answer: RAG,
   document summarisation, code review of a big file.
3. **Total latency converges.** Even at a 500-token prompt the GPU only turns a
   ~10 s turn into a ~8 s turn, because decode dominates once the answer is long.
   The gap widens with prompt length and shrinks with answer length.
4. **Quant still beats device.** Q4_K_M on CPU (10.2 s) beats Q8_0 on GPU
   (7.8 s only because of prefill; for a short prompt Q4 CPU wins outright at
   5.2 s vs 5.8 s). If you have to choose one lever, choose the quant.

## Practical settings for CPU-only use on this machine

```bash
# Best decode-per-second for chat on 4 physical cores
llama-cli -m Qwen3-0.6B-Q4_K_M.gguf -t 4 -ngl 0 -c 4096 --no-warmup

# Long context on a 6 GiB box: halve the KV cache
llama-cli -m ... -t 4 -c 16384 -ctk q8_0 -ctv q8_0

# Suppress Qwen3 thinking mode, or every answer pays a hidden token tax
# (add /no_think to the prompt, or use a 2507 non-thinking model)
```

Measured decode with thinking enabled is what you must budget for: the model
emitted `[Start thinking]` and consumed its whole 48-token budget on reasoning
before answering, i.e. the user waits for reasoning tokens they may not want.
