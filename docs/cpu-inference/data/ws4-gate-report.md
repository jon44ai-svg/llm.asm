# WS4 SmolLM2 Gate Report — no-QK-norm branch on WS5-merged main

- **Worktree:** `/home/jon/.commandcode/worktrees/llm.asm/ws4-noqk` (branch `worktree-ws4-noqk`)
- **Base:** rebased onto `main` @ `36f88be` (includes WS5 merge `8afcf8c`); WS4 commit `fb61cff` + gate fixups below.
- **Date (UTC):** ended 2026-12-12.
- **Verdict: PASS.** Real SmolLM2-360M-Instruct exports with the QK-norm flag auto-cleared, runs `--raw` bit-faithfully vs the no-QK oracle, chats/stops via the WS5 specials path, and Qwen3 regression is byte-identical on legacy + flagged artifacts. Qwen2.5 bisect control not needed (SmolLM2 passed). llama.cpp comparison skipped honestly — no llama binary exists on this host.

## 1. Rebase onto WS5-merged main

WS4's retry3 work was **uncommitted WIP** at `90003c8` (5 modified files + untracked `updates-ws4.jsonl`). Committed as `e8647ef`, then `git rebase main`. Three mechanical conflicts, all resolved keeping **both** features:

| File | Resolution |
|---|---|
| `shared/constants.inc` | `CTX_QK_NORM@408` kept (WS4); WS5 six fields shifted +8 → `CTX_IM_START@416, IM_END@420, THINK_START@424, THINK_END@428, NL@432, NL2@436`; `CTX_SIZE=440`. Grep-verified: no duplicate offsets, `g_ctx: resb CTX_SIZE` only consumer. |
| `scripts/export_weights.py` | Flags line combined: `(FLAG_QK_NORM if has_qk_norm else 0) \| FLAG_SPECIALS`; eos from WS5 resolver (not hardcoded). |
| `scripts/export_gguf.py` | Same combination; WS5 `pack_header_ext` retained, WS4 arch-probe/conditional flag retained. |

`scripts/verify_ref.py` and `shared/transformer.asm` auto-merged clean (both features present: `qk_norm` flag-read + `--raw` + WS5 specials/v3; loader store + recipe branch + S3c gate + WS5 specials block). Post-rebase: `make check`, `make os-check`, `make train-check` all PASS; `py_compile` OK.

## 2. Download (disk-gated)

**Disk check (before download):** WSL `df -h /home/jon` → 883G avail (virtual, ignored). Windows C: via PowerShell `Get-PSDrive C` → **2,409,275,392 B free (2.41 GB) ≥ 1.5 GB gate → PASS**.

Downloaded **only** `HuggingFaceTB/SmolLM2-360M-Instruct` needed files into worktree `models/smolLM2-360m-bf16/` (gitignored) via `snapshot_download(allow_patterns=[...])`:

| File | Size | sha256 |
|---|---:|---|
| `model.safetensors` | 725,731,056 B (692 MiB) | `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e` |
| `config.json` | 846 B | `224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee` |
| `tokenizer.json` | 2,104,556 B | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| `tokenizer_config.json` | 3,764 B | `4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df` |
| `generation_config.json` | 132 B | `87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013` |
| `special_tokens_map.json` | 655 B | (in dir) |

Resolve URLs: `https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/<file>`. No other downloads.

SmolLM2 facts: Llama arch, hidden 960, 32 layers, 15 heads / 5 kv, head_dim derived 64, vocab 49152, tied embeddings, **no `q_norm`/`k_norm` tensors in any layer** (291 tensors; only input/post norms). Specials resolver (dry-run + export): `im_start=1, im_end=2, think_start/think_end=ABSENT, nl=198, nl2=1116, eos_1=2, eos_2=0` (brief's "eos2" = eos_1 slot 2, confirmed).

### Exporter fix required (gate finding)

First export failed: `KeyError: 'Ą'` in `build_tokenizer_blob`. SmolLM2's HF vocab **omits 21 single-byte GPT-2 pieces** — bytes `04,06,13,14,16,1d,c0,c1,f1,f2,f5–ff` (invalid standalone UTF-8 / unused controls; HF tokenizer encodes valid text fine, Qwen3's vocab is complete). The engine's `byte_to_tok[256]` table needs all 256 slots (both asm tokenizer and `verify_ref.encode_bpe` index it unconditionally). **Fix in `scripts/export_weights.py`:** missing byte slots map to `<|endoftext|>` (id 0 for SmolLM2), with a loud print listing the bytes; unreachable from valid UTF-8 prompts. Assert fallback exists. This is a general exporter robustness fix, not SmolLM2-specific.

Export result: `.asmbin v2, flags 0x15` (TIED|FP16_SCALES|SPECIALS; **QK bit clear — tensor-probe auto-cleared**), eos `2/0`, ext bytes `1,2,ABSENT,ABSENT,198,1116`, stride `10,452,480` B × 32, size 393,537,280 B.

## 3. Gate 2 — `--raw` prefill logits vs no-QK oracle

Prompt `"Hello"` → `[19556]`. `verify_ref --raw` oracle (`qk_norm=False` confirmed) vs asm `--dump-logits`:

| Binary | max_abs_diff | mean_abs_diff | cosine | top-1 | top-10 | greedy (8) |
|---|---:|---:|---:|---|---|---|
| **FAST_Q8=0** (exact FP32 acts) | **3.03e-05** | 8.0e-06 | **1.000000000** | agree (216) | agree | **8/8 identical** `[216,33,32×6]` = `" 1000000"` |
| FAST_Q8=1 (INT8×INT8, default) | 2.236 | 0.646 | 0.99585 | agree (216) | disagree (near-ties) | 8/8 identical |

FAST_Q8=1's looser diff is the documented INT8×INT8 activation-quantization approximation, **not** a no-QK defect: the Qwen3 flagged control in the identical harness shows the same class (`max_abs=2.668`, cos=0.969 on this 1-token near-tie prompt; README's 34-token prompt shows 0.583/cos=0.99965 / 64/64 greedy), and FAST_Q8=0 on Qwen3 is exact (1.5e-05). The FAST_Q8=0 result (3e-05) proves loader recipe + S3c gate + oracle parse agree bit-faithfully on the no-QK layout with **real** SmolLM2 weights (superseding retry3's synthetic stripped-Qwen3 artifact).

**PyTorch FP32 cross-check** (direct, since `--ref-dir` needs `accelerate` in this env and HF full-template includes SmolLM2's system prompt — harness artifacts, not engine bugs):
- Engine-ids chat: PT gen **identical** to asm/python-ref (`[19556,17,1073,416,339,724,346,1834,47]`, `"Hello! How can I help you today?"`); logits vs python-ref max_abs=0.670, cos=0.99972, top-1 match — consistent with Q8_0+FAST_Q8 approximation.
- Full HF template: gen differs at token 6 (`4237 "assist"` vs `724 "help"`) — system-prompt conditioning, expected.
- Raw `"Hello"`: PT FP32 top-1 = 28, its #2 = 216 (asm/ref pick); near-tie flipped by quantization — no action.

**llama.cpp:** no `llama-cli`/`llama-bench` binary found in worktree `build/`, main tree, or `~/llama.cpp` → **skipped honestly** (SmolLM2 Q4_K_M GGUF exists in main `models/gguf/` if a future host has the binary; it cannot take the v3 packed path anyway at dim=960).

## 4. Gate 3 — chat smoke (WS5 path)

`asm-llm -p "Hello!" -n 16 --print-tokens` (identical under FAST_Q8=1 and =0):

```
PROMPT_TOKENS:1,4093,198,19556,17,2,198,1,520,9531,198
GEN_TOKENS:19556,17,1073,416,339,724,346,1834,47     -> "Hello! How can I help you today?"
```

- Starts `[1, 4093, …]` exactly as briefed (`4093`=".BPE('user')"; assistant = `[520,9531]` BPE-derived, no hardcoded role ids).
- Stops after 9 tokens on **eos 2** (`<|im_end|>`); never emits terminator `1` (`<|im_start|>`, bos). Think block correctly absent (SmolLM2 has no think tokens; loader stored `TOK_ABSENT` pair, chat builder skipped it).

## 5. Gate 4 — Qwen3 regression (abbreviated WS5 method)

Same prompt `"Hello!"`, `-n 12`, patched binary (FAST_Q8=1 production build):

- **Legacy artifact** (main `models/qwen3-0.6b-q8_0.asmbin`, v2 flags `0x7`, no specials ext): prompt `[151644,872,198,9707,0,151645,198,151644,77091,198,151667,271,151668,271]` (fallback constants incl. think block), gen `[9707,0,2585,646,358,7789,498,3351,30]`, stdout `"Hello! How can I assist you today?"`.
- **WS5-flagged artifact** (fresh export via patched exporter, v2 flags `0x17`, ext = Qwen3 constants `151644,151645,151667,151668,198,271`, same stride/eos): **byte-identical stdout and token lines** (verified programmatically).

## 6. Gate 5 — Qwen2.5 control

**Not run — not needed.** It was the bisect control for a SmolLM2 failure; SmolLM2 passed cleanly. No Qwen2.5 download performed.

## 7. Notes / residual

- Timing figures in smokes were correctness-only; load was ≥0.8 throughout (no timing claims made). SmolLM2 decode looked healthy (~12–18 tok/s at 8 threads on this loaded box; not a benchmark).
- `verify_ref --ref-dir` crashes in this env (`accelerate` missing) and its HF-template token check mismatches by design for SmolLM2 (full template vs engine minimal template). Pre-existing harness limitations, unrelated to WS4; PT cross-check done directly instead.
- `.gguf` v3 path for SmolLM2 still blocked by dim=960 %256 (out of WS4 scope; Q8_0 safetensors path is the proven gate route).
- Artifacts: `models/smolLM2-360m-q8_0.asmbin` (393 MB, gitignored), scratch dumps under session scratchpad `ws4/`.
