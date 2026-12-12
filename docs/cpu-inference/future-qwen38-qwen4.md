# Future plan: testing Qwen3.8 and Qwen4 on consumer CPU

Status: **not runnable on this machine today.** This is a gated plan, not a result.
Written 2026-11-27 from verified Hugging Face configs and GGUF file listings; see
[`sources.md`](sources.md) for the citation convention.

## 1. Verified inventory (checked against the HF API)

| Model | Released | Architecture | Shape | GGUF status |
|---|---|---|---|---|
| `Qwen/Qwen3.8-27B` | 2026-08-05 | `Qwen3_5ForConditionalGeneration`, hybrid (linear key heads = 16) | 64L, hidden 5120, 24 Q / 4 KV, head_dim 256, interm 17408, vocab 248320, ctx 262144 | **Full quant range** in `unsloth/Qwen3.8-27B-GGUF` |
| `Qwen/Qwen3.8-Flash-Next` | 2026-08-24 | `Qwen4ExpForConditionalGeneration` (`qwen4_exp_text`), sparse MoE | 48L, hidden 2560, 24 Q / 2 KV, head_dim 256, **512 experts / 10 active**, moe_interm 640, ctx 262144 | **Only `mmproj-*.gguf` and an `mtp-*.gguf` head** — no main model file |
| `Qwen/Qwen3.8-2.4T-A95B` | 2026-08-08 | `Qwen3_5MoeForCausalLM` | 92L, hidden 8192, **512 experts / 10 active** | Out of scope (2.4T total) |
| `Qwen/Qwen4-35B-A3B` | **2026-12-03** | `Qwen4MoeForConditionalGeneration` (`qwen4_moe_text`) | 40L, hidden 2048, 16 Q / 2 KV, head_dim 256, **256 experts / 8 active**, moe_interm 512, vocab 248320, ctx **1048576** | **Only `mmproj-*.gguf`** — no main model file |

GGUF sizes that actually exist for Qwen3.8-27B (decimal GB):

| Quant | Size | Verdict on 6 GiB RAM |
|---|---:|---|
| UD-IQ1_S | 6.19 | larger than total RAM |
| UD-IQ2_XXS | 7.21 | out |
| UD-Q2_K_XL | 9.95 | out |
| UD-IQ3_S | 12.04 | out |
| UD-Q3_K_XL | 13.15 | out |
| UD-Q4_K_M | 16.56 | out (needs ~24 GiB) |
| Q8_0 | 29.05 | out |

## 2. Why they cannot be tested on this hardware

The fit rule from [`choosing-cpu-models.md`](choosing-cpu-models.md) §2 is
`weights + KV + ~0.7 GiB ≤ usable RAM`, which is ~4.5–5 GiB here.

- **Qwen3.8-27B**: the *smallest published quant* is 6.19 GB before KV cache and
  runtime. It does not fit even with zero context, and 27B at that quant would be
  far slower than Qwen3-0.6B. Not testable on 6 GiB.
- **Qwen4-35B-A3B**: 35B total. The MoE caveat matters — decode reads only the
  *active* experts (3B per token), so its decode speed should behave like a ~3B
  model, but **all 35B of weights must still be resident**, which is ~20 GB at
  Q4. So it is a 32 GiB-RAM-class model, not a small one. This is the single most
  interesting future test *if* RAM is upgraded.
- **Qwen3.8-Flash-Next / Qwen4-35B-A3B today**: no main GGUF exists, so there is
  nothing to download even if RAM were free. Nothing to do but watch.

## 3. Hardware gates

| Model | Minimum realistic host | Disk | Note |
|---|---:|---:|---|
| Qwen3.8-27B @ UD-IQ1_S (6.19 GB) | **≥10 GiB RAM** | ≥7 GB | Lowest quant; quality unproven, expect degradation |
| Qwen3.8-27B @ UD-Q4_K_M (16.56 GB) | **≥24 GiB RAM** | ≥17 GB | The quant you would actually want |
| Qwen4-35B-A3B @ Q4 (~20 GB est.) | **≥32 GiB RAM** | ≥21 GB | Estimate: no GGUF published to measure |
| Qwen3.8-Flash-Next | unknown | unknown | Blocked on a main GGUF |

Do not start any of these on this 6 GiB / 15 GB-disk machine; it would swap and
the numbers would be meaningless.

## 4. Prerequisite check before any download

```bash
# 1. Does a runnable main GGUF exist yet? (ignores mmproj/mtp heads)
curl -fsSL "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main" \
 | python3 -c "import json,sys;[print(f\"{e['size']/1e9:.2f}GB {e['path']}\") for e in json.load(sys.stdin) if e['path'].endswith('.gguf') and 'mmproj' not in e['path'] and 'mtp-' not in e['path']]"

# 2. Real free RAM / disk (WSL df lies; check the Windows volume)
free -g
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile \
  -Command '"C: free = {0:N1} GB" -f ((Get-PSDrive C).Free/1GB)'
```

Gate: only proceed if a main GGUF exists **and** free RAM is at least the gate in
§3 plus ~2 GiB headroom.

## 5. Test protocol (reuse the existing harness)

Same measurement discipline as the current report, so results are comparable:

1. **Correctness first.** `llama-cli` with a fixed prompt, `-t <physical cores>`,
   greedy; confirm coherent output. A model that loads but emits garbage is a
   FAIL, not a slow pass.
2. **Speed.** `llama-bench` with `-p 512 -n 128 -r 3 -o md` and
   `-p 2048 -n 64 -r 2 -o md`, at 4 threads (or the new box's physical core count).
   Record `pp` and `tg` with stdev.
3. **Memory.** `/usr/bin/time -f "maxRSS=%M KB"` on a short run; report RSS.
4. **Quality.** `scripts/eval-small-models.sh` (10-question exact-match battery)
   **and** a larger set — a 27B-class model should clearly beat 6/10, so add 20–30
   more items and a few instruction-following/JSON checks before drawing
   conclusions from a tiny battery.
5. **Long context**, MoE-specific: measure decode at 4K, 16K and 32K context for
   Qwen4-35B-A3B, since KV growth and expert routing are where MoE CPU inference
   diverges from dense.
6. **Baseline everything against Qwen3-0.6B and Qwen3-1.7B** on the same box and
   the same prompts. Never report an absolute tok/s without a same-host baseline.

Record into `docs/cpu-inference/data/` as a new TSV + MD, and add a row to the
comparison table; do not overwrite the existing measurements.

## 6. Interpretation rules (decide in advance)

- **Adopt a model only if it beats the incumbent on quality at acceptable speed.**
  Concretely: ≥2 battery points better *and* ≥5 tok/s decode on the target box.
- **MoE fairness.** Compare Qwen4-35B-A3B against a dense model of similar *active*
  size (≈3B) for speed, and against dense 27–35B for quality. Do not compare its
  tok/s to a 35B dense model and call it a win.
- **Quant floor.** If the only quant that fits is ≤IQ2, record quality loss with
  the battery before recommending it; a model that only runs at IQ1_S is a
  science experiment, not a tool.
- **Do not claim a result from a swapper.** If the host swaps, the run is
  inconclusive; say so.

## 7. Trigger conditions

Re-open this plan when **any** of these becomes true:

1. A **main GGUF** (not mmproj/MTP) appears for `Qwen4-35B-A3B` or
   `Qwen3.8-Flash-Next`.
2. RAM is upgraded to **≥32 GiB** — enough for Qwen4-35B-A3B at Q4 (or Qwen3.8-27B
   at Q4 on ≥24 GiB).
3. A **smaller Qwen4 / Qwen3.8 dense** variant is released (≤4B), which would fit
   the current machine's budget immediately.
4. A CPU-optimised runtime lands something relevant (e.g. better MoE offload), in
   which case re-run the Phase-2 style cost comparison before believing it.

Until then the answer stays: **Qwen3-0.6B and Qwen3-1.7B are the largest models
this machine should be asked to run, and Qwen3.8/Qwen4 are out of reach.**
