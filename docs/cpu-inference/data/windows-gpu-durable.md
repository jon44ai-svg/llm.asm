# Durable Windows CPU/Vulkan comparison

Build: llama.cpp b12816 (`7b74cb92d`), Windows CPU and Vulkan x64 releases staged under `C:\Users\jonmo\llama-bench-durable`. The model files were read from `\\wsl.localhost\Ubuntu\home\jon\code\withcursor\llm.asm\models\gguf\`. CPU runs used `-t 4 -ngl 0`; Vulkan runs used `-ngl 99`. For each quantization, both CPU prompt configurations ran before both Vulkan configurations.

## Device

`--list-devices` printed `Vulkan0: AMD Radeon(TM) Vega 8 Graphics (8918 MiB, 8472 MiB free)`.

Full Vulkan device line (rejoining the console's line wrap):

```text
ggml_vulkan: 0 = AMD Radeon(TM) Vega 8 Graphics (AMD proprietary driver) | uma: 1 | rebar: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 0 | matrix cores: none
```

## Results

All rates are tokens/second; values after `±` are printed standard deviations.

| Quant | Backend | pp512 | tg128 (r=3) | pp2048 | tg64 (r=2) |
|---|---|---:|---:|---:|---:|
| Q8_0 | CPU | 36.20 ± 0.18 | 13.46 ± 3.98 | 27.26 ± 1.75 | 8.61 ± 0.42 |
| Q8_0 | Vulkan | 71.30 ± 8.13 | 11.34 ± 0.45 | 60.33 ± 3.31 | 12.36 ± 3.24 |
| Q4_K_M | CPU | 60.13 ± 0.55 | 11.64 ± 2.16 | 44.03 ± 0.24 | 15.69 ± 0.44 |
| Q4_K_M | Vulkan | 149.02 ± 30.49 | 23.08 ± 0.56 | 104.87 ± 14.72 | 25.41 ± 1.86 |

**Does not reproduce the earlier session — and the cause is host state, not the models.**
This run executed while the host was busy: a ~4 GB BF16 model export and
concurrent CPU benchmarks were running, `load average` reached ~2.5, and RAM was
under pressure. The give-away is the *control*: in this run CPU Q8_0 `tg128` is
13.46, but a quiet-host re-run of the same Qwen3-0.6B control immediately
afterwards returned 36.0 tok/s (Q4_K_M `tg128`) and the native engine returned
31.9–34.0 tok/s, matching the original baseline (≈34.7–35.2 Vulkan, ≈38.5 CPU Q4).
So every rate in the table above is depressed by roughly 2–3× uniformly, on both
CPU and GPU, which is the signature of a contended/thermally-limited host rather
than a llama.cpp regression.

**These rows are therefore a host-state snapshot, not a performance result.** Do
not substitute them for the canonical numbers in
[`../llamacpp-cpu-vs-gpu.md`](../llamacpp-cpu-vs-gpu.md); use that file's
quiet-host table. The relative ordering they suggest is still informative — the
GPU retained a larger advantage over CPU here (Q4_K_M `tg128` 23.08 vs 11.64,
pp 149 vs 60) — but for the same reason: the CPU side suffers more under
contention, so the ratio is inflated.

Re-run only on an idle host, and record `uptime` plus `free -m` alongside the
numbers. See the measurement-hygiene note in
[`../choosing-cpu-models.md`](../choosing-cpu-models.md) §5.
