# CPU inference baseline: measured facts about this machine

Purpose: pin down the target hardware and the already-exported artifacts before
selecting new quantized models. Every number here was read off this machine on
2026-11-27; nothing is estimated.

## Host CPU / memory (measured)

| Fact | Value | How observed |
|---|---|---|
| CPU | AMD Ryzen 5 3450U with Radeon Vega Mobile Gfx | `lscpu` |
| Topology | 4 cores / 8 threads (2 threads per core), 1 socket, 1 NUMA node | `lscpu`, `nproc` = 8 |
| ISA features present | `avx`, `avx2`, `fma`, `f16c`, `sse4_2`, `bmi1`, `bmi2` | `lscpu` flags |
| ISA features **absent** | no `avx512*`, no `avx_vnni`, no `amx` | `lscpu` flags |
| Cache | L1d 128 KiB (4 inst), L1i 256 KiB (4 inst), L2 2 MiB (4 inst), **L3 4 MiB** (1 inst) | `lscpu` |
| RAM | 6 GiB total, ~1 GiB available at time of measurement | `free -g` |
| Virtualization | runs as a guest (Microsoft Hypervisor, `AMD-V`) | `lscpu` |
| GPU visible to WSL | **none** — `/dev/dri` absent; Vulkan enumerates only `llvmpipe (LLVM 20.1.2, 256 bits)`, `deviceType = CPU` | `ls /dev/dri`, `vulkaninfo` |
| GPU reachable from Windows | AMD Radeon Vega 8 (`1002:15d8`), Vulkan 1.2.196 | `plan.md` §6, Windows `vulkaninfo` |

**Disk is not what WSL reports.** `df -h /` inside WSL claims ~897 GB free on
`/dev/sdd`, but the underlying Windows volume `C:` has **14.6 GB free**
(`Get-PSDrive C` → `FreeGB : 14.6`, `UsedGB : 461.2`). Treat ~15 GB as the real
budget for downloaded models and build artifacts, and check the Windows volume
before large downloads rather than trusting `df`.

Consequences that drive every later recommendation:

- `avx2`/`fma`/`f16c` matches the requirements of `01-qwen3-inference/` and of
  `llama.cpp` CPU builds, so both paths are usable.
- **No AVX-512 and no VNNI** means the repo's `FAST_Q8=1` INT8×INT8 kernel
  (`vpabsb`/`vpsignb`/`vpmaddubsw`/`vpmaddwd`) is the fastest integer path this
  chip can execute; any model choice that assumes AMX/VNNI acceleration is out.
- **4 MiB L3 and ~6 GiB RAM** is the hard budget. A model plus its KV cache must
  fit in a few GiB, so this is a ≤8B-class machine and realistically ≤4B for
  comfortable use with a long context.

## Artifacts already present in `models/`

| Path | Size (measured) | State |
|---|---|---|
| `models/qwen3-0.6b-bf16/` | 1.7 GiB | **complete** — `config.json`, `model.safetensors` (1,503,300,328 B), `tokenizer.json` (11,422,654 B) |
| `models/qwen3-0.6b-q8_0.asmbin` | 614 MiB | **complete** export, v2 FP16 block scales, matches README (613.66 MiB / 643,469,504 B) |
| `models/qwen3-1.7b-bf16/` | 11 MiB | **INCOMPLETE** — only `config.json` + `tokenizer.json`; `model.safetensors` is absent |

The 1.7B directory is a config/tokenizer-only stub: the weights were never
downloaded. Anything that claims to run 1.7B today is wrong, and a 1.7B export
needs a `hf download` of `model.safetensors` first.

## Model configs as shipped (read from `config.json`)

Both are `Qwen3ForCausalLM`, `torch_dtype: bfloat16`, `rope_theta: 1e6`,
`max_position_embeddings: 40960`, `rms_norm_eps: 1e-6`, `vocab_size: 151936`,
EOS `151645`, BOS `151643`, `tie_word_embeddings: true`, no sliding window, no
RoPE scaling.

| Field | Qwen3-0.6B | Qwen3-1.7B |
|---|---:|---:|
| `hidden_size` (dim) | 1024 | 2048 |
| `intermediate_size` | 3072 | 6144 |
| `num_hidden_layers` | 28 | 28 |
| `num_attention_heads` | 16 | 16 |
| `num_key_value_heads` | 8 | 8 |
| `head_dim` | 128 | 128 |
| derived Q dim (`heads×head_dim`) | 2048 | 2048 |
| derived KV dim (`kv_heads×head_dim`) | 1024 | 1024 |

Both sizes keep `16` query heads and `8` KV heads at `head_dim = 128`, so Q dim
and KV dim are identical across 0.6B and 1.7B — only the residual width
(`dim`/`intermediate_size`) doubles. That is why the existing loader's shape
checks (`shared/transformer.asm`, `Q8_MAX_K = 16384`) already cover 1.7B
without touching the assembly: shapes stay ≤ 6144 and are multiples of 32.

## What the current exporter accepts

`scripts/export_weights.py` asserts the following per-layer tensor shapes, which
is the exact set of architectures this repo can consume today
(`scripts/export_weights.py:283-301`):

- `input_layernorm.weight` `(dim)`, `post_attention_layernorm.weight` `(dim)`
- `q_norm.weight` `(head_dim)`, `k_norm.weight` `(head_dim)`
- `q_proj` `(n_heads*head_dim, dim)`, `k_proj` `(n_kv_heads*head_dim, dim)`,
  `v_proj` `(n_kv_heads*head_dim, dim)`, `o_proj` `(dim, n_heads*head_dim)`
- `gate_proj` `(hidden_dim, dim)`, `up_proj` `(hidden_dim, dim)`,
  `down_proj` `(dim, hidden_dim)`
- `embed_tokens` exactly `(vocab_size, dim)`, and a single shared `final_norm`
- every layer must have an identical 64-byte-aligned stride

That signature is plain Qwen3 dense (QK-Norm + SwiGLU + GQA). It does **not**
accept MoE layers, hybrid/linear-attention layers, VL towers, or any family whose
tensor names differ — full stop, regardless of what a GGUF contains.
