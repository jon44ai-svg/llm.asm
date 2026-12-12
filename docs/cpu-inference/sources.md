# Sources: Qwen3 and small-model GGUF landscape

This is the raw, cited data dump gathered on 2026-11-27 for
[`choosing-cpu-models.md`](choosing-cpu-models.md). Facts are grouped by origin;
anything not confirmed against a primary source is labelled **UNVERIFIED**
rather than guessed. GB values are decimal GB from the Hugging Face API
`tree/main` endpoint (`size/1e9`).

## 1. Qwen3 dense architecture (HF `config.json` + model-card Model Overview)

| Model | Params (total / non-emb) | Layers | Hidden | Interm. | Q/KV heads | head_dim | Vocab | rope_theta | tie_emb | Native ctx / config max_pos | Source |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|---|
| Qwen3-0.6B | 0.6B / 0.44B | 28 | 1024 | 3072 | 16 / 8 | 128 | 151936 | 1e6 | true | 32768 / 40960 | https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json |
| Qwen3-1.7B | 1.7B / 1.4B | 28 | 2048 | 6144 | 16 / 8 | 128 | 151936 | 1e6 | true | 32768 / 40960 | https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json |
| Qwen3-4B | 4.0B / 3.6B | 36 | 2560 | 9728 | 32 / 8 | 128 | 151936 | 1e6 | true | 32768 (+131072 YaRN) / 40960 | https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json |
| Qwen3-8B | 8.2B / 6.95B | 36 | 4096 | 12288 | 32 / 8 | 128 | 151936 | 1e6 | false | 32768 (+131072 YaRN) / 40960 | https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json |
| Qwen3-14B | 14.8B / 13.2B | 40 | 5120 | 17408 | 40 / 8 | 128 | 151936 | 1e6 | false | 32768 (+131072 YaRN) / 40960 | https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json |
| Qwen3-32B | 32.8B / 31.2B | 64 | 5120 | 25600 | 64 / 8 | 128 | 151936 | 1e6 | false | 32768 (+131072 YaRN) / 40960 | https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json |
| Qwen3 family | 6 dense (0.6/1.7/4/8/14/32B) + 2 MoE (30B-A3B, 235B-A22B), Apache-2.0 | | | | | | | | | Blog: 32K (0.6–4B) / 128K (8–32B) | https://qwenlm.github.io/blog/qwen3/ |
| Qwen3-4B-Instruct-2507 | 4B class, rope_theta 5e6, ctx 262144 | 36 | 2560 | 9728 | 32 / 8 | 128 | 151936 | 5e6 | true | 262144 / 262144 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/config.json |

Local check: the repo's own `models/qwen3-0.6b-bf16/config.json` and
`models/qwen3-1.7b-bf16/config.json` agree with every column above for 0.6B and
1.7B, including `rope_theta: 1e6` and `tie_word_embeddings: true`.

## 2. Published GGUF file sizes

### 2a. Qwen official `Qwen/Qwen3-*-GGUF`

| Repo | Q4_K_M | Q5_0 | Q5_K_M | Q6_K | Q8_0 | Source |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B | — | — | — | — | 0.64 | https://huggingface.co/api/models/Qwen/Qwen3-0.6B-GGUF/tree/main |
| Qwen3-1.7B | — | — | — | — | 1.83 | https://huggingface.co/api/models/Qwen/Qwen3-1.7B-GGUF/tree/main |
| Qwen3-4B | 2.50 | 2.82 | 2.89 | 3.31 | 4.28 | https://huggingface.co/api/models/Qwen/Qwen3-4B-GGUF/tree/main |
| Qwen3-8B | 5.03 | 5.72 | 5.85 | 6.73 | 8.71 | https://huggingface.co/api/models/Qwen/Qwen3-8B-GGUF/tree/main |
| Qwen3-14B | 9.00 | 10.26 | 10.51 | 12.12 | 15.70 | https://huggingface.co/api/models/Qwen/Qwen3-14B-GGUF/tree/main |
| Qwen3-32B | 19.76 | 22.64 | 23.21 | 26.88 | 34.82 | https://huggingface.co/api/models/Qwen/Qwen3-32B-GGUF/tree/main |

Qwen publishes **only Q8_0** for 0.6B and 1.7B; Q4_K_M and up for 4B+.

### 2b. `unsloth/Qwen3-*-GGUF` (UD-* = Unsloth Dynamic 2.0)

| Repo | Q2_K | Q3_K_M | IQ4_XS | Q4_K_M | Q5_K_M | Q6_K | Q8_0 | UD-Q2_K_XL | UD-Q4_K_XL | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B | 0.30 | 0.35 | 0.37 | 0.40 | 0.44 | 0.50 | 0.64 | 0.30 | 0.41 | https://huggingface.co/api/models/unsloth/Qwen3-0.6B-GGUF/tree/main |
| Qwen3-1.7B | 0.78 | 0.94 | 1.01 | 1.11 | 1.26 | 1.42 | 1.83 | 0.80 | 1.13 | https://huggingface.co/api/models/unsloth/Qwen3-1.7B-GGUF/tree/main |
| Qwen3-4B | 1.67 | 2.08 | 2.27 | 2.50 | 2.89 | 3.31 | 4.28 | 1.70 | 2.55 | https://huggingface.co/api/models/unsloth/Qwen3-4B-GGUF/tree/main |
| Qwen3-8B | 3.28 | 4.12 | 4.58 | 5.03 | 5.85 | 6.73 | 8.71 | 3.50 | 5.14 | https://huggingface.co/api/models/unsloth/Qwen3-8B-GGUF/tree/main |
| Qwen3-14B | 5.75 | 7.32 | 8.14 | 9.00 | 10.51 | 12.12 | 15.70 | 6.07 | 9.16 | https://huggingface.co/api/models/unsloth/Qwen3-14B-GGUF/tree/main |
| Qwen3-32B | 12.34 | 15.97 | 17.71 | 19.76 | 23.21 | 26.88 | 34.82 | 12.80 | 20.02 | https://huggingface.co/api/models/unsloth/Qwen3-32B-GGUF/tree/main |
| UD 2.0 definition | per-layer dynamic quant-type selection, >1.5M-token calibration, works on MoE + dense | | | | | | | | | https://docs.unsloth.ai/basics/unsloth-dynamic-v2.0-gguf |

### 2c. Other providers

| Repo | Files (GB) | Source |
|---|---|---|
| `bartowski/Qwen_Qwen3-4B-GGUF` | Q2_K 1.67, Q3_K_M 2.08, IQ4_XS 2.27, Q4_K_M 2.50, Q5_K_M 2.89, Q6_K 3.31, Q8_0 4.28 | https://huggingface.co/api/models/bartowski/Qwen_Qwen3-4B-GGUF/tree/main |
| `ggml-org/Qwen3-4B-GGUF` | Q4_K_M 2.50, Q8_0 4.28, f16 8.05 | https://huggingface.co/api/models/ggml-org/Qwen3-4B-GGUF/tree/main |
| `ggml-org/Qwen3-1.7B-GGUF` | Q4_K_M 1.28, Q8_0 2.17, f16 4.07 | https://huggingface.co/api/models/ggml-org/Qwen3-1.7B-GGUF/tree/main |

Note the naming trap: `bartowski/Qwen3-4B-GGUF` returns 404; the real repo id
inserts an underscore (`Qwen_Qwen3-4B`). The ggml-org 1.7B Q4_K_M (1.28 GB) is
larger than the unsloth one (1.11 GB), so provider matters even at the same
quant label.

## 3. Qwen3 generation and release facts

| Item | Fact | Source |
|---|---|---|
| Hybrid thinking | One model, two modes. `enable_thinking` (default `True`) plus in-band soft switches `/think` and `/no_think`; the most recent instruction in a turn wins | https://huggingface.co/Qwen/Qwen3-4B-GGUF/raw/main/README.md ; https://github.com/QwenLM/Qwen3 |
| Chat template | Interleaved `<think>...</think>`; the Jinja template strips prior thinking from history; `/no_think` emits an empty `<think></think>` | https://huggingface.co/Qwen/Qwen3-4B-GGUF/raw/main/README.md |
| Sampling | Thinking: T=0.6, top_p=0.95, top_k=20, min_p=0, no greedy. Non-thinking: T=0.7, top_p=0.8, top_k=20, min_p=0. `presence_penalty` 1.5 when quantized | https://huggingface.co/Qwen/Qwen3-4B-GGUF/raw/main/README.md |
| Original release | 2025-04-29, the "Qwen3-2504" series | https://github.com/QwenLM/Qwen3 |
| 2507 split | `Qwen3-Instruct-2507` is non-thinking only (no `<think>` output) and `Qwen3-Thinking-2507` is thinking only (template auto-includes `<think>`). Only 235B-A22B, 30B-A3B, 4B; up to 256K ctx | https://github.com/QwenLM/Qwen3 |
| 2507 dates | 235B-Instruct 2025-07-21, 235B-Thinking 2025-07-25, 30B-Instruct 2025-07-30, 30B-Thinking 2025-07-31, 4B-Instruct/Thinking 2025-08-06, 1M-token update 2025-08-08 | https://github.com/QwenLM/Qwen3 |
| Qwen3-Next | `Qwen/Qwen3-Next-80B-A3B-Thinking` created 2025-09-09; 80B total / 3B active MoE, hybrid Gated DeltaNet + Gated Attention, 48 layers, thinking-only | https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking/raw/main/README.md |
| Qwen3-VL | `Qwen/Qwen3-VL-4B-Instruct` and `-8B-Instruct` created 2025-10-11, Apache-2.0, image-text-to-text | https://huggingface.co/api/models/Qwen/Qwen3-VL-4B-Instruct |
| 2507 GGUF | unsloth publishes `Qwen3-4B-Instruct-2507-GGUF` and `-Thinking-2507-GGUF` (Q4_K_M 2.50, UD-Q4_K_XL 2.55, Q8_0 4.28) | https://huggingface.co/api/models/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/main |

## 4. Small non-Qwen3 GGUF peers

| Model | Arch (where verified) | License / ctx | Q4_K_M (GB) | Model card |
|---|---|---|---|---|
| Gemma 3 1B-it | 1B, text-only | gemma / 32K | ggml-org 0.81 (Q8_0 1.07) | https://huggingface.co/google/gemma-3-1b-it |
| Gemma 3 4B-it | 4B multimodal (+0.85 GB mmproj) | gemma / 128K | ggml-org 2.49; unsloth UD-Q4_K_XL 2.54 | https://huggingface.co/google/gemma-3-4b-it |
| Llama 3.2 1B-Instruct | 1B | llama3.2 / 128K | unsloth 0.81 | https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct |
| Llama 3.2 3B-Instruct | 3B | llama3.2 / 128K | unsloth 2.02 | https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct |
| Phi-4-mini-instruct | 32L, hidden 3072, interm 8192, heads 24/8, vocab 200064, rope 1e4, tie=true | MIT / 128K | unsloth 2.49 | https://huggingface.co/microsoft/Phi-4-mini-instruct/raw/main/config.json |
| SmolLM3-3B | 36L, hidden 2048, interm 11008, heads 16/4, vocab 128256, rope 5e6, tie=true, GQA + NoPE, hybrid reasoning | Apache-2.0 / 64K native, 128K YaRN | unsloth 1.92 | https://huggingface.co/HuggingFaceTB/SmolLM3-3B/raw/main/config.json |
| Ministral 3 3B-Instruct-2512 | 3.4B LM + 0.4B vision encoder | Apache-2.0 / 256K | UNVERIFIED | https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512 |
| Granite 4.0-h-micro | exact params UNVERIFIED | Apache-2.0 | ibm 1.94 | https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF |
| Granite 4.0-h-tiny | exact params UNVERIFIED | Apache-2.0 | unsloth 4.25 | https://huggingface.co/unsloth/granite-4.0-h-tiny-GGUF |
| DeepSeek-R1-Distill-Qwen-1.5B | 28L, hidden 1536, interm 8960, heads 12/2, vocab 151936, rope 1e4 | MIT / 128K | unsloth 1.12 | https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/raw/main/config.json |
| DeepSeek-R1-Distill-Qwen-7B | 28L, hidden 3584, interm 18944, heads 28/4, vocab 152064, rope 1e4 | MIT / 128K | unsloth 4.68 | https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json |

DeepSeek-R1-Distill-Qwen-1.5B is architecturally Qwen2 (`rope_theta 1e4`,
`vocab 151936`, 12/2 heads), **not** Qwen3 — its per-layer tensors lack
`q_norm`/`k_norm`, so the repo's exporter would reject it.

## 5. llama.cpp CPU quant/thread guidance (primary docs)

| Topic | Fact | Source |
|---|---|---|
| Quantizer | `llama-quantize` converts BF16/F32 GGUF; `--pure` forces one type for all tensors; `--imatrix` applies an importance matrix | https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md |
| vnni | `llama-quantize` supports `--token-embedding-type` / `--output-tensor-type`; i-quants (`IQ*`) use an importance matrix and generally need it to be competitive | https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md |
| HF default quant | `-hf/--hf-repo` defaults to `Q4_K_M` when present | https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md |
| Threads | `-t/--threads` is `-1` (auto). Docs: start at 1 and double until throughput stops improving, then step back; oversubscription hurts | https://github.com/ggml-org/llama.cpp/blob/master/docs/development/token_generation_performance_tips.md |
| KV cache types | `-ctk/-ctv` default `f16`; accepts `f32/f16/bf16/f8_e4m3/q8_0/q4_0/q4_1/iq4_nl/q5_0/q5_1` | https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md |
| 8B reference table | Llama-3.1-8B (hardware unspecified on the page): Q2_K_S 2.78 GiB @ 90.01 t/s gen, Q4_K_M 4.58 GiB @ 71.93 t/s, Q8_0 7.95 GiB @ 50.93 t/s | https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md |

## 6. 2026 sub-1B candidates (verified against the HF API)

All configs read from `https://huggingface.co/<id>/raw/main/config.json`; all file
sizes from `https://huggingface.co/api/models/<repo>/tree/main`.

| Model | Arch (`config.json`) | Layers | Hidden | Heads/KV | head_dim | Vocab | ctx | Q4_K_M | Source |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `Qwen/Qwen3.5-0.8B` | `Qwen3_5ForConditionalGeneration` / `qwen3_5_text` | 24 | 1024 | 8/2 | 256 | 248320 | 262144 | 0.533 GB | https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/main |
| `Qwen/Qwen3.5-2B` | `Qwen3_5ForConditionalGeneration` | 24 | 2048 | 8/2 | 256 | 248320 | 262144 | — | https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/config.json |
| `LiquidAI/LFM2.5-350M` | `Lfm2ForCausalLM` | 16 | 1024 | 16/8 | — | 65536 | 32768* | 0.229 GB | https://huggingface.co/LiquidAI/LFM2.5-350M/raw/main/README.md |
| `LiquidAI/LFM2.5-230M-Base` | `Lfm2ForCausalLM` | 14 | 1024 | 16/8 | — | 65536 | 128000 (cfg) | — | https://huggingface.co/LiquidAI/LFM2.5-230M-Base/raw/main/config.json |
| `google/gemma-4-E2B-it` | `Gemma4ForConditionalGeneration` | 35 | 1536 | 8/1 | 256 | 262144 | 131072 | 2.4 GB (IQ2/Q2) | https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main |
| `openbmb/MiniCPM5-1B` | `LlamaForCausalLM` | 24 | 1536 | 16/2 | 128 | 130560 | 131072 | 0.688 GB | https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/tree/main |
| `google/gemma-3-270m-it` | `gemma3` | — | — | — | — | — | 32K | 0.253 GB | https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/tree/main |
| `LiquidAI/LFM2-350M` (prev gen) | `Lfm2ForCausalLM` | 16 | 1024 | 16/8 | — | 65536 | 128000 | 0.229 GB | https://huggingface.co/LiquidAI/LFM2-350M-GGUF/tree/main |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | `LlamaForCausalLM` | 32 | 960 | 15/5 | — | 49152 | 8192 | 0.271 GB | https://huggingface.co/unsloth/SmolLM2-360M-Instruct-GGUF/tree/main |
| `Qwen/Qwen2.5-0.5B-Instruct` | `Qwen2ForCausalLM` | 24 | 896 | 14/2 | — | 151936 | 32768 | 0.491 GB | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main |

\* model card states 32,768 context while `config.json` field
`max_position_embeddings` is 128,000; both values are recorded rather than
resolved.

Other 2026 lineups confirmed to exist (not benchmarked here):
`Qwen/Qwen3.5-4B`, `-9B`, `-27B`, `Qwen3.5-35B-A3B`;
`google/gemma-4-12B-it`, `-26B-A4B-it`, `-31B-it`;
`LiquidAI/LFM3-1.7B`, `LFM2.5-1.2B-Instruct`, `LFM2.5-2.6B`;
`ibm-granite/granite-4.2-3b`, `-8b`, `-30b`; `openbmb/MiniCPM5-2B`.
Overwhelmingly >4B, so outside the RAM budget for CPU-only use on 6 GiB.

Vendor benchmark table for LFM2.5-350M and its peers (GPQA/MMLU-Pro/IFEval/
IFBench/Multi-IF, plus CaseReportBench/BFCLv3/BFCLv4/τ²-Bench), and the vendor's
own statements ("not recommended for knowledge-intensive tasks and programming",
313 tok/s decode on AMD CPU) are transcribed in
[`lfm2-350m-assessment.md`](lfm2-350m-assessment.md) §1.

## 7. Explicitly UNVERIFIED

- CPU decode tok/s and RAM for every Qwen3 size/quant **on this Ryzen 5 3450U**
  from a primary source. No such benchmark exists. The numbers in
  `choosing-cpu-models.md` §5 are my own measurements, not citations.
- Qwen-official GGUF sizes for 0.6B/1.7B below Q8_0, and for 4B–32B at
  Q2_K/Q3_K_M/IQ4_XS — not published in those repos.
- `Qwen/Qwen3-4B-Instruct-2507-GGUF` (official) — 404/401; only unsloth's exists.
- Gemma 3 / Llama 3.2 exact layer/head configs — gated (401), not fetched.
- Granite 4.0 micro/tiny exact parameter counts and context length.
- Ministral 3 3B GGUF file sizes.
- An explicit llama.cpp doc sentence recommending Q4_K_M for <8B models — only
  the HF-default behaviour is verified.
- The hardware behind llama.cpp's published tok/s table.
