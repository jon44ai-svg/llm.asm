# Fine-tuning LFM2.5, and what can be turned into `.asmbin`

Two questions answered from primary sources and from the exporter/loader code in
this repo. Written 2026-11-27.

## 1. Can you fine-tune or distill LFM2.5?

**Fine-tuning: yes, and it is the vendor's recommended path.**
`LiquidAI/LFM2.5-350M` has a dedicated **`LFM2.5-350M-Base`** checkpoint intended
for fine-tuning, and the model card documents four recipes with tooling:

| Method | Tooling documented on the model card |
|---|---|
| CPT (continued pre-training) | Unsloth |
| SFT (supervised fine-tuning) | Unsloth, TRL |
| DPO | TRL |
| GRPO | Unsloth, TRL |

Constraints to know before you commit:

- **Licence is `lfm1.0`, not Apache/MIT** (`license: other`, `license_name: lfm1.0`).
  Read the terms before commercial use or redistribution; it is not the same
  freedom as the Qwen3 series.
- **Architecture is hybrid**, 16 layers = 10 double-gated convolution blocks + 6
  GQA blocks. Fine-tuning is supported through Transformers/Unsloth/TRL, but
  anything that assumes a plain transformer (custom kernels, naive LoRA patches)
  will not apply cleanly.
- **32,768-token context**, 65,536 vocab, knowledge cutoff mid-2024. Weak on
  knowledge and programming by design — fine-tuning is best aimed at format,
  style and a narrow task, not at adding world knowledge.
- Expect to need ~1–2 GB VRAM/RAM for LoRA on a 350M model — comfortably within
  this machine if you do it on CPU (slow but feasible), or trivially on any GPU.

**Distillation: possible, but unsupported and it is the wrong direction.**
There is no official distillation tooling. What you *can* do is standard
knowledge distillation: generate outputs from a larger teacher, then SFT the 350M
on them. Two honest caveats:

1. A 350M student has very little capacity; the measured ceiling here was 4–5/10
   on a trivial QA battery. Distilling into it will mostly transfer *style and
   format*, not reasoning.
2. If your goal is "get Qwen3-1.7B quality in a small model", distillation is the
   hard way. Just run Qwen3-1.7B Q4_K_M (9/10 measured, 10.7 tok/s) — it already
   exists and fits.

## 2. Can any of these be converted to `.asmbin`?

`.asmbin` is **not a GGUF converter target**. It is this repo's private format,
produced only by `scripts/export_weights.py` from **HuggingFace BF16/F32
safetensors**, quantised to **Q8_0 only** (block 32, per-row split, int8). So:

- **A GGUF cannot be transformed into `.asmbin`.** There is no reader for GGUF in
  this repo. "Add heavily quantized GGUF models" therefore means *either* run them
  in `llama.cpp`, *or* write a new export path + kernels. Re-exporting the original
  BF16 weights gives you Q8_0, never Q4.
- The exporter asserts an exact tensor set, so only plain **Qwen3 dense** passes:
  `q_proj`/`k_proj`/`v_proj`/`o_proj`, `gate_proj`/`up_proj`/`down_proj`,
  `input_layernorm`/`post_attention_layernorm`, plus **per-head `q_norm`/`k_norm`**,
  one shared `final_norm`, and `embed_tokens == lm_head` when tied.

| Model family | `.asmbin` possible? | Why |
|---|---|---|
| **Qwen3-0.6B** | **Yes, verified** | Native reference; 33.8 tok/s Q8_0 |
| **Qwen3-1.7B** | **Yes, verified** | Exported and run with no source changes |
| Qwen3-4B | **Probably yes** (untested) | Same signature; dim 2560 / interm 9728, all ≤ `Q8_MAX_K` 16384 |
| Qwen3-8B | Shape-legal, impractical | dim 4096 / interm 12288 fit, but Q8_0 artifact ≈ 8.7 GB > RAM |
| Qwen3-14B / 32B | **No** | `intermediate_size` 17408 / 25600 exceed `Q8_MAX_K = 16384`; loader rejects |
| Qwen3.5 / Qwen3.8 / Qwen4 | **No** | Different arch (`qwen3_5_text`, `qwen4_moe_text`) with linear-attention and MoE tensors the exporter does not know |
| **LFM2.5-350M** | **No** | 10 double-gated convolution blocks; no `q_norm`/`k_norm`; needs a new backend |
| Gemma 3 / Gemma 4 | **No** | Different norm/attention layout; Gemma 4 is multimodal |
| SmolLM2 / MiniCPM5 | **No** | Llama architecture — no `q_norm`/`k_norm`, different tensor names |
| Qwen2.5-0.5B | **No** | Qwen2 architecture — no QK-Norm |

**Bottom line:** the only models this engine can ingest are Qwen3 dense 0.6B,
1.7B, and probably 4B. Supporting anything else is a code project (new loader
branch + kernels + tests), not a conversion.

## 3. Was `llmasm` (the native engine) actually useful?

**Yes — as a research artifact; no — as a production engine.** The evidence:

| Question | Answer | Evidence |
|---|---|---|
| Does it run 1.7B without changes? | **Yes** | Exported `qwen3-1.7b-q8_0.asmbin`, ran unmodified; see [`data/qwen3-1.7b-native.md`](data/qwen3-1.7b-native.md) |
| Is it fast? | Competitive at 0.6B, **slower at 1.7B** | Native 0.6B Q8_0 33.82 vs llama.cpp Q8_0 ≈25.6 tok/s (native is *faster*); native 1.7B Q8_0 **9.42** vs an estimated llama.cpp Q8_0 ≈7 — so native still looks ahead on pure speed |
| Can it run the good quants? | **No** | Q8_0 only. No Q4_K_M. That single fact costs ~1.75× decode speed, which is exactly the gap between 33.8 (native 0.6B) and 36.0 (llama.cpp 0.6B Q4_K_M) despite native being the faster *kernel* |
| Can it run non-Qwen3 models? | **No** | See table above — LFM2.5, Gemma, SmolLM2, Qwen2.5, Qwen3.5 are all rejected by the loader |
| Does it have a loader safety story? | **No** | [`safety_assessment_plan.md`](../../safety_assessment_plan.md) already flags that `model_init` does not enforce `K <= Q8_MAX_K` (16384) — a header with a larger dimension is a BSS smash on the fast path. `llama.cpp` validates and refuses |

So the native engine's real contribution is threefold:

1. **It proved the assembly path scales** from 0.6B to 1.7B with zero loader
   changes — that was the experiment, and it succeeded.
2. **It is the faster Q8_0 kernel.** At the same quantisation it beats
   llama.cpp's CPU path, which is a genuine result for hand-written AVX2/FMA.
3. **It is a teaching/reference implementation** with a Python oracle
   (`scripts/verify_ref.py`) — something llama.cpp will never give you.

Its ceiling is also clear: **Q8_0-only and Qwen3-dense-only**. Until someone adds
a Q4 kernel and a second architecture, `llama.cpp` remains the engine you
actually use, and `llmasm` is the engine you learn from. Both statements are
true at once.

## 4. What more *storage* would unlock (RAM unchanged at 6 GiB)

Storage is not the binding constraint for most of this list — RAM is. With more
disk but the same 6 GiB, the genuinely testable additions are ≤4B dense models:

| Model | Q4_K_M | Fits 6 GiB? | Expected decode |
|---|---:|---|---:|
| Qwen3-4B / Qwen3-4B-Instruct-2507 | 2.50 GB | Yes (~2.9 GiB total) | ~5 tok/s (est.) |
| Qwen3-1.7B Q8_0 (GGUF, for a Q8 llama.cpp comparison) | 1.83 GB | Yes | ~7 tok/s (est.) |
| Phi-4-mini-instruct | 2.49 GB | Yes | untested |
| SmolLM3-3B | 1.92 GB | Yes | untested |
| Granite 4.2-3B | ~2 GB | Yes | untested |
| Gemma 4 E2B | ~2.4 GB + ~1 GB mmproj | Marginal | untested, multimodal overhead |
| Qwen3-8B | 5.03 GB | **No** (needs ~6.5 GiB+) | would swap |
| Qwen3.8-27B UD-IQ1_S | 6.19 GB | **No** | not runnable |

**Storage alone buys you the ≤4B tier.** To test 8B, 14B, 27B, or Qwen4-35B-A3B
you need **more RAM**, not just disk: 8B wants ~10 GiB, 14B ~16 GiB, Qwen3.8-27B
at IQ2 ~16 GiB, Qwen4-35B-A3B at Q4 ~32 GiB.

WSL disk note: deleting files here frees space inside the WSL `ext4.vhdx`, but
Windows `C:` does not see it back until the vhdx is compacted
(`wsl --shutdown`, then `Optimize-VHD`/`diskpart compact`). So a deletion is not a
Windows free-space win by itself.
