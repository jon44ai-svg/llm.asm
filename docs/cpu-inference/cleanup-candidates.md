# Cleanup candidates (recorded, NOT deleted)

Files that are safe to remove once confirmed. **Nothing here has been deleted.**
Recorded 2026-11-27 after the benchmark work in this directory. All paths were
verified to exist at the time of recording; sizes are exact `ls`/`Get-ChildItem`
values.

## 1. Extracted archives — WSL (reclaim ~60.8 MB)

Both were fully extracted into sibling directories that remain in place, so the
archives are redundant. The extracted binaries are what reproduces the
benchmarks.

| Path | Size | Status |
|---|---:|---|
| `build/llama.cpp-bin/llama-b12816-bin-ubuntu-x64.tar.gz` | 23,493,207 B | extracted → `llama-b12816-bin-ubuntu-x64/` |
| `build/llama.cpp-bin/llama-b12816-bin-ubuntu-vulkan-x64.tar.gz` | 37,296,781 B | extracted → `llama-b12816-bin-ubuntu-vulkan-x64/` |

## 2. Windows archives — NO LONGER PRESENT (nothing to reclaim)

While this manifest was being written, Windows cleaned
`C:\Users\jonmo\AppData\Local\Temp\llama-bench-win\` entirely. Confirmed:
`Test-Path` returns `False`, and `C:` free space rose from 10.3 GB to **14.5 GB**.
The zips *and* the extracted `bin-cpu\` / `bin-vulkan\` builds are gone.

| Path | Was | Status |
|---|---:|---|
| `C:\Users\jonmo\AppData\Local\Temp\llama-bench-win\llama-b12816-bin-win-cpu-x64.zip` | 24.2 MB | **gone** (external temp cleanup) |
| `C:\Users\jonmo\AppData\Local\Temp\llama-bench-win\llama-b12816-bin-win-vulkan-x64.zip` | 37.5 MB | **gone** (external temp cleanup) |

Consequence: the GPU rows in
[`llamacpp-cpu-vs-gpu.md`](llamacpp-cpu-vs-gpu.md) are still valid measurements,
but reproducing them now requires re-downloading both zips and re-extracting to a
temp directory. `%TEMP%` is not durable storage and should not be relied on for
anything you intend to re-run later.

## 3. GGUF models no longer needed for the documented conclusions (reclaim ~1.41 GB)

All three were benchmarked; their numbers are already recorded in
[`choosing-cpu-models.md`](choosing-cpu-models.md) §7 and
[`data/`](data/), and every one is re-downloadable from the documented
Hugging Face repo. Keeping them is optional.

| Path | Size | Why it can go |
|---|---:|---|
| `models/gguf/MiniCPM5-1B-Q4_K_M.gguf` | 688,065,920 B | Only used for one speed row (25.77 tok/s); not a recommended model |
| `models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf` | 491,400,032 B | Included only to show Qwen2 arch is *slower* than Qwen3-0.6B; not recommended |
| `models/gguf/LFM2-350M-Q4_K_M.gguf` | 229,309,376 B | Superseded by `LFM2.5-350M-Q4_K_M.gguf`, which is the model actually assessed |

## 3b. Qwen3-1.7B BF16: shards DELETED 2026-11-27

`Qwen/Qwen3-1.7B` publishes **two BF16 shards**, not a single `model.safetensors`.
The exporter requires a monolith, so the export work packaged the shards into one
`model.safetensors`. **Per user instruction, the two shards have been deleted**;
the merged monolith is retained so re-export keeps working.

| Path | Size | Status |
|---|---:|---|
| `models/qwen3-1.7b-bf16/model-00001-of-00002.safetensors` | 3,441,185,608 B | **deleted** |
| `models/qwen3-1.7b-bf16/model-00002-of-00002.safetensors` | 622,329,984 B | **deleted** |
| `models/qwen3-1.7b-bf16/model.safetensors` | 4,063,515,608 B | **kept** (exporter input) |

Freed ~4.06 GB inside WSL. **Windows `C:` did not change**, because WSL2 stores
this filesystem in `ext4.vhdx`; the space returns to Windows only after the vhdx
is compacted (`wsl --shutdown`, then `Optimize-VHD` or `diskpart compact vdisk`).
That compaction requires shutting down WSL, so it was not run.

`models/qwen3-1.7b-bf16/model.safetensors.index.json` is now a stale index that
references the deleted shards; it is 25 KB and was left in place.

## 3c. GGUF models — KEPT (user decision 2026-11-27)

The three non-recommended GGUFs in §3 are **retained for now** by explicit
decision. They remain candidates for later removal (~1.41 GB).

## 4. Models to KEEP (do not delete)

| Path | Size | Why |
|---|---:|---|
| `models/gguf/Qwen3-0.6B-Q8_0.gguf` | 639,447,744 B | Exact-quant match for the repo's `.asmbin`; CPU/GPU comparison baseline |
| `models/gguf/Qwen3-0.6B-Q4_K_M.gguf` | 396,705,472 B | Recommended default small model |
| `models/gguf/Qwen3.5-0.8B-Q4_K_M.gguf` | 532,517,120 B | The 2026 successor to 0.6B; measured in §7 |
| `models/gguf/LFM2.5-350M-Q4_K_M.gguf` | 229,312,224 B | The model assessed in [`lfm2-350m-assessment.md`](lfm2-350m-assessment.md) |
| `models/gguf/gemma-3-270m-it-Q4_K_M.gguf` | 253,115,424 B | Fastest model measured; QA-battery comparison point |
| `models/gguf/SmolLM2-360M-Instruct-Q4_K_M.gguf` | 270,590,560 B | Highest QA-battery score (6/10) |

## Disk context

WSL's `df` is misleading (it reports the virtual disk, not the Windows volume).
The real budget is the Windows `C:` volume, which measured **14.6 GB free** at
the start of this work and **~10.3 GB free** after the model downloads. Deleting
everything in §1–§3 would return roughly **1.5 GB**.

## Explicitly not a cleanup candidate

- `models/qwen3-0.6b-bf16/` and `models/qwen3-0.6b-q8_0.asmbin` — the repo's own
  artifacts, needed by the documented build and verification steps.
- `models/qwen3-1.7b-bf16/` — incomplete (config + tokenizer only) but it is the
  starting point for the recommended 1.7B upgrade, not junk.
- `build/llama.cpp-bin/*/` and `%TEMP%\llama-bench-win\bin-*` — the extracted
  binaries the benchmark reproductions depend on.
