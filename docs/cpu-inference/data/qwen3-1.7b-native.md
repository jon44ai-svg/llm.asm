# Qwen3-1.7B on the unchanged native assembly engine

> **Throughput numbers superseded 2026-11-27.** The timing table later in this
> file was taken while the host was busy (the export's own 4 GB read plus
> concurrent benchmarks). Clean idle-host numbers are **9.42 tok/s decode /
> 11.69 tok/s prefill** for 1.7B Q8_0 vs 33.82 / 44.86 for 0.6B — see
> [`qwen3-1.7b-report.md`](qwen3-1.7b-report.md). Do not quote this file's
> 4.16 tok/s or its derived speed ratios. The **compatibility finding, artifact
> sizes, and RSS figures are unaffected.**

**Result: yes.** The existing `build/asm-llm` loaded the newly exported Qwen3-1.7B Q8_0 artifact with no loader, exporter, or `.asmbin`-format changes in this task and returned coherent English. No source or config file was changed and the binary was not rebuilt. Each result below is a single measurement, not a repeated-run distribution.

## Environment and compatibility

- WSL Ubuntu 24.04 x86-64, 4 threads; Windows C: had 14.6 GB free before download and 6.3 GB free after monolithic BF16 input creation.
- `free -m` immediately before export reported 5,355 MiB available (total 6,891 MiB).
- `/home/jon/code/withcursor/llm.asm/models/qwen3-1.7b-bf16/config.json`: dim 2048, hidden 6144, 28 layers, 16 Q heads, 8 KV heads, head_dim 128, vocab 151936, tied embeddings.
- All projection K values are nonzero multiples of 32 and at most 16384. The tokenizer and hash table are unchanged and the exporter checked the fixed stride and tied embeddings.
- `/home/jon/code/withcursor/llm.asm/build/asm-llm` was not rebuilt or modified.

## Export

The requested `hf download Qwen/Qwen3-1.7B model.safetensors ...` returned HTTP 404: the official repository currently provides two BF16 shards (and did so in its initial weights upload). Both shards and their index were downloaded without overwriting the config or tokenizer. A scratchpad utility streamed the raw, unmodified BF16 tensors into the single `model.safetensors` input required by the existing exporter. This is input packaging only: the export script, assembly loader, and `.asmbin` layout are unchanged. All 311 raw tensor payloads (4,063,479,808 bytes) were subsequently compared byte-for-byte with the source shards.

```
hf download Qwen/Qwen3-1.7B model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json --local-dir models/qwen3-1.7b-bf16
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q8_0.asmbin --scale-dtype fp16
```

Exporter output (elapsed 113.66 s):

- Format: ASML v2 Q8_0 with fp16 scales, flags `0x7`; tied embeddings verified exactly (`max_diff=0.0`).
- Layer stride: **53,494,784 bytes**, identical for all 28 layers.
- `off_tokenizer=128`; `off_embed=9,973,952`; `off_layers=340,586,688`; `off_final_norm=1,838,440,640`.
- Total `.asmbin` size: **1,838,448,832 bytes (1,753.28 MiB)**.
- Monolithic BF16 input size: **4,063,515,608 bytes (3.78441 GiB of tensor data)**.
- Config SHA-256 remained `1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197`; tokenizer remained `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.

## Generation and throughput

Prompt: `Explain how a CPU cache works in 3 concise sentences.` Commands used `-n 64 -t 4`.

```
./build/asm-llm -m models/qwen3-1.7b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64 -t 4
```

1.7B output (three correct, coherent sentences):

```
1. A CPU cache is a small, fast memory that stores frequently accessed data to speed up processing.
2. It reduces the time the CPU spends waiting for data from main memory.
3. The cache is organized in levels, with the fastest level being closest to the CPU.
```

```
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64 -t 4
```

0.6B output (also coherent):

```
A CPU cache is a small amount of memory used to store frequently accessed data and instructions. It helps speed up processing by storing data that is likely to be used again. The cache is organized in a way that allows it to quickly retrieve data from memory when needed.
```

| Model | Artifact bytes | Prefill tokens | Prefill ms | Prefill tok/s | Decode tokens | Decode ms | Decode tok/s | Peak RSS KB (hi run) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 643,469,504 | 25 | 3,148.61 | 7.94 | 53 | 4,985.60 | 10.43 | 626,616 |
| Qwen3-1.7B | 1,838,448,832 | 25 | 6,619.18 | 3.78 | 58 | 13,716.68 | 4.16 | 1,793,516 |

The TSV's `peak_rss_kb` values come from the separate `hi`/16-token `/usr/bin/time` commands documented below, not the 64-token generation runs.

The models stopped at different token counts (58 versus 53), hence unequal decode times. **1.7B / 0.6B artifact size ratio = 2.85709x; decode-speed ratio = 0.398849x (2.506x slower, 60.12% lower decode throughput).** Prefill-speed ratio is 0.476071x.

## Peak RSS

Each sequential command used the required `/usr/bin/time -f "maxRSS=%M KB"` measurement:

```
/usr/bin/time -f "maxRSS=%M KB" ./build/asm-llm -m models/qwen3-1.7b-q8_0.asmbin -p "hi" -n 16 -t 4
# Hello! How can I assist you today? 😊
# prefill: 13 tok in 3374.66 ms (3.85 tok/s)
# decode: 11 tok in 2836.07 ms (3.53 tok/s, threads=4)
# maxRSS=1793516 KB
```

```
/usr/bin/time -f "maxRSS=%M KB" ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "hi" -n 16 -t 4
# Hello! How can I assist you today?
# prefill: 13 tok in 1030.40 ms (12.62 tok/s)
# decode: 9 tok in 802.01 ms (9.97 tok/s, threads=4)
# maxRSS=626616 KB
```

Peak RSS ratio is 2.86223x (1,710.6 MiB versus 611.9 MiB). These short-run timings are included only as RSS context; the required 64-token runs above provide the main throughput comparison.
