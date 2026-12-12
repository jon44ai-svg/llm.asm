# llama.cpp CPU vs GPU comparison on this machine

Measured 2026-11-27 on the Ryzen 5 3450U / Vega 8 described in
[`hardware-baseline.md`](hardware-baseline.md). Same model file, same llama.cpp
build (`b12816`, commit `7b74cb92d`), same prompt/gen lengths as the repo's
README benchmark (`pp34` / `tg64`), 3 repetitions.

## Why both sides are on Windows

WSL has no GPU: `/dev/dri` is absent and `llama-bench` in the Vulkan build reports
`ggml_vulkan: No devices found.` Vulkan on Windows enumerates the real device
(`Vulkan0: AMD Radeon(TM) Vega 8 Graphics`, `uma: 1`, warp 64). So the GPU rows
run under Windows. To keep the comparison same-host and same-OS, the CPU rows
below are the **Windows** CPU backend, not the faster WSL one — comparing WSL CPU
against Windows GPU would inflate the GPU by ~36% for reasons that have nothing
to do with the GPU.

## Results (`llama-bench`, decode `tg64`, 3 runs, ± is stdev)

| Model / quant | Backend | Offload | Decode tok/s | Prefill tok/s |
|---|---|---|---:|---:|
| Qwen3-0.6B Q8_0 | CPU | `-t 4 -ngl 0` | 25.61 ± 0.56 | 63.79 ± 3.79 |
| Qwen3-0.6B Q8_0 | Vulkan | `-ngl 99` | **35.20 ± 0.15** | 132.77 ± 1.04 |
| Qwen3-0.6B Q8_0 | Vulkan | `-ngl 16` (16/28 layers) | 32.88 ± 0.12 | 106.28 ± 0.43 |
| Qwen3-0.6B Q4_K_M | CPU | `-t 4 -ngl 0` | **44.79 ± 0.51** | 104.10 ± 13.92 |
| Qwen3-0.6B Q4_K_M | Vulkan | `-ngl 99` | 39.98 ± 0.34 | 132.90 ± 1.64 |

## What the numbers say

1. **On this shared-memory APU the GPU wins by only ~37%** at Q8_0 (35.20 vs
   25.61), and it is *slower* than the CPU at Q4_K_M (39.98 vs 44.79). Vega 8 has
   no matrix cores (`matrix cores: none`, `int dot: 0`) and shares DDR4
   bandwidth with the CPU, so the win is a bandwidth/occupancy artefact, not
   compute. This is the same conclusion `plan.md` §7 reached from the matvec
   probe: at ~0.4–0.9 GB/s effective, the port is not economically compelling
   for single-token decode.
2. **Quantisation buys more than the GPU does.** Q4_K_M on the *CPU* is 44.79
   tok/s — 75% faster than Q8_0 on the CPU and 27% faster than Q8_0 on the GPU.
   For a CPU-only user the single highest-leverage decision is the quant, not the
   device.
3. **Prefill is where the GPU actually helps** (133 vs 64 tok/s), because batched
   prompt processing is compute-bound. If the workload is long prompts with short
   answers, the GPU matters; for chat-style decode it barely does.
4. **Partial offload is not a middle ground worth chasing** (16 layers: 32.88
   tok/s, worse than full offload and only marginally better than CPU), since
   split weights still pay PCIe/coherency costs on an `uma: 1` device.

## Cross-engine: this repo's assembly engine vs llama.cpp, both CPU

| Engine | Quant | Threads | Decode tok/s | Notes |
|---|---|---:|---:|---|
| `llm.asm` `build/asm-llm` | Q8_0 (`.asmbin` v2) | 4 | ~30–34 | WSL, `data/decode-2026-11-27.tsv` |
| `llama.cpp` CPU | Q8_0 (GGUF) | 4 | ~33.8 | WSL, `llama-bench` |
| `llama.cpp` CPU | Q8_0 (GGUF) | 4 | 25.61 | **Windows** |

WSL-versus-WSL is the fair cross-engine row: the hand-written assembly engine and
llama.cpp land within noise of each other on Q8_0 decode at 4 threads on this
CPU, which matches the README's EPYC result (a small `llm.asm` advantage at low
thread counts). The Windows rows are for the GPU comparison only and should not
be read as an engine ranking.

## Reproduction

```bash
# Linux CPU side (WSL)
B=build/llama.cpp-bin/llama-b12816-bin-ubuntu-x64
LD_LIBRARY_PATH=$B $B/llama-bench -m models/gguf/Qwen3-0.6B-Q8_0.gguf -p 34 -n 64 -t 4 -r 3

# The GPU side must run on Windows (WSL has no Vulkan device):
#   1. download llama-b12816-bin-win-cpu-x64.zip and -win-vulkan-x64.zip
#   2. llama-bench.exe -m \\wsl.localhost\Ubuntu\...\models\gguf\Qwen3-0.6B-Q8_0.gguf \
#        -p 34 -n 64 -t 4 -ngl 0 -r 3          # CPU
#      llama-bench.exe -m ... -p 34 -n 64 -ngl 99 -r 3   # GPU
```

Binaries live in `build/llama.cpp-bin/` (Linux) and GGUFs in `models/gguf/`. The
Windows staging directory `%TEMP%\llama-bench-win\` was **removed by an external
temp cleanup after these measurements were taken** (verified: `Test-Path` is
false, `C:` free rose back to 14.5 GB). The GPU numbers above remain valid, but
re-running them means re-downloading both `llama-b12816-bin-win-{cpu,vulkan}-x64.zip`
assets and extracting them into a durable directory, not `%TEMP%`.

Also note `%TEMP%` is not durable: if you repeat this, stage under a path you
control (for example a directory on `C:` you created) so the binaries survive long
enough to compare against.
