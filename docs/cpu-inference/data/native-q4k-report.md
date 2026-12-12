# Native Q4_K (v3) — WS1 finish report

Date: 2026-12-12. Worktree: `/home/jon/.commandcode/worktrees/llm.asm/ws1-q4k`
(baseline `44d7526`). Host: 8-CPU x86-64 (AVX2/FMA/F16C), 6.9 GiB RAM,
`./build/asm-llm -t 4`, prompt "Explain in one sentence how a CPU cache
works." (23 prefill tokens), `-n 48`.

## Format contract (FROZEN for Wave 2 — WS2/WS4/WS5/WS6 depend on this)

`.asmbin` **v3**: header `version=3`, `flags = TIED_EMB(1)|QK_NORM(2)|KQUANT(8)
= 0xB`. Header bytes 112–119 (`HDR_OFF_LM_HEAD`) hold the **kind-table
file offset**; bytes 120–127 are zero. Kind table at file tail (64B-aligned):
`byte 0 = embed/lm_head tag`, then `n_layers` × uint16 LE words; bits
`[2i,2i+1]` = tag of matrix `i` in order `(q,k,v,o,gate,up,down)`.
Tags: `0/1 = Q8_0` (rejected in v3), `2 = Q4_K` packed (144 B / 256 elems),
`3 = Q6_K` packed (210 B / 256 elems). **Every matrix including embed must
share one tag (homogeneous)** — the loader validates this and derives one
`blk_bytes ∈ {144,210}`; row stride `= K/256 * blk_bytes`, `K` multiple of
256 required for dim/hidden/q_dim. Layer layout mirrors `export_weights.py`:
4×F32 norms (attn_norm, attn_q_norm, attn_k_norm, ffn_norm) then the 7
matrices, `ALIGN64` before each matrix, fixed `layer_stride` incl. trailing
pad64. Norms are verbatim F32 from GGUF. Tokenizer blob: `export_weights.
build_tokenizer_blob()` from HF `tokenizer.json` (see exporter source note).
Dispatch kinds in `shared/threads.asm`: `tp_matmul_kquant` kind `1=Q4_K`,
`2=Q6_K` (tag−1); FP32 activations (`matmul_q4k_range`/`matmul_q6k_range`).

**Qwen3-0.6B-Q4_K_M is mixed** (embed Q6_K; per layer v/down Q6_K except
layers 3,4,6,7,9,10,12,13,15,16,18,19,21,22 pure Q4_K; 168 Q4_K + 28 Q6_K
matrix tensors, 310 total incl. norms) — verbatim packing can never pass the
homogeneity gate. The shipped exporter mode `--requantize-q4k` requantizes
only the Q6_K tensors (dequant via `gguf_import.tensor_f32`, requant via
`quantize_q4k_rows`, the exact inverse of `gguf_import._q4k_ggml`) and emits a
homogeneous **all-Q4_K** file (embed tag 2, every layer word `0x2AAA`).
Any Wave-2 change to tag bits, offsets 112–127, homogeneity, or stride math
re-opens WS1.

## Files changed (this worktree)

- `shared/matmul.asm` — **ported predecessor fix** (was only in main tree):
  Q4_K FMA operand-order bug (accumulate into ymm12–15 via `vmulps`/`vsubps`
  + `vfmadd231ps`, previously FMA into the q operand then `vaddps`); row-base
  in `rbp`/`r15` (inner `eax` clobbered the `rax` row accumulator on rows >0).
- `shared/transformer.asm` — **ported predecessor fix**: tag→kind `add r9,+1`
  → `add r9,-1` at qkv/o/gate-up/down (tag 2→kind 1 Q4_K, tag 3→kind 2 Q6_K;
  `+1` mis-dispatched Q4_K as Q6_K); scratch `r10`→`rax` for kind-table base.
- `01-qwen3-inference/test_q4k.asm`, `scripts/test_q4k.py` — **ported**:
  8-row multi-row matmul oracle (catches row-addressing bugs the 1-row test
  missed).
- `scripts/verify_q4k.py` — **ported** (new, 148 lines): serial harness
  (build → kernel unit → Q8_0 regression → greedy same-prompt → tok/s medians
  of 3, load-gated <0.2).
- `scripts/export_gguf.py` — **gap fix**: added `--requantize-q4k` mode +
  `quantize_q4k_rows()` (see contract above); `--verbatim`/`--allow-mixed`
  preserved. Without it the exporter exits 2 on Q4_K_M and emits nothing the
  loader accepts — this was the WS1 blocker.
- `docs/cpu-inference/data/native-q4k-report.md` — this report.
- `docs/cpu-inference/progress/updates-ws1.jsonl` — estimate/checkpoint/
  actual/lesson rows (schema per `dashboard-format.md`).
- Artifact (gitignored): `models/qwen3-0.6b-q4k.asmbin`, **345,477,376 B
  (329.47 MiB)**, exported in ~16 s from
  `models/gguf/Qwen3-0.6B-Q4_K_M.gguf` + `models/qwen3-0.6b-bf16/tokenizer.json`
  (copies in worktree `models/`, both gitignored).

## Commands + numbers

All serial, one benchmark at a time. `make check` PASS (build + file/readelf).
Kernel unit (`scripts/test_q4k.py build/test_math_q4k`):
`dequant_row_q4k/q6k max_abs_diff = 0.000e+00` (synthetic + real GGUF
blk.0.attn_q row0 vs `gguf_import.tensor_f32`);
`matmul_q4k_range |asm−ref| = 1.411e-07`, 8-row max `2.905e-07`;
`matmul_q6k_range = 2.160e-07`, 8-row max `1.485e-06` — **PASSED**.
Q8_0 regression (`scripts/test_math.py build/test_math`): all targets met
(most matmul err 9.5e-07 < 1e-5) — **PASSED**.
Export audit (independent Python re-read of the artifact vs GGUF via
`gguf_import`): v3/flags 0xB, `off_kinds` tail table homogeneous `0x2AAA`,
norms verbatim, Q4_K-native tensors verbatim, requantized Q6_K→Q4_K corr vs
GGUF floats: embed rows 0.9973/0.9973/0.9971/0.9953 (rows 0/1/5000/last),
L0 v 0.9970, L0 down 0.9967 — matches the Q4_K-vs-Q8_0 oracle baseline
corr 0.9973. (The predecessor main-tree artifact, same size, scores only
0.970 on embed row0 — a weaker quantizer; this worktree's artifact supersedes
it. Do not ship the main-tree copy.)
Greedy same-prompt (`-n 48 -t 4`, both EOS-terminated coherently):
- Q8_0 control: "A CPU cache is a small amount of memory used to store
  frequently accessed data and instructions, improving the speed of data
  access and reducing the need for more memory."
- Q4_K v3: "A CPU cache is a small, fast memory that temporarily stores
  frequently used data and instructions to speed up processing."
Same opening tokens, correct English — Q4_K-class output at Q8_0 tolerance.
Tok/s (decode, `-t 4`, `verify_q4k.py` step [5/5], medians of 3,
idle-gated load1 0.18–0.19, serial): **Q8_0 control 35.17 tok/s**
(runs 34.85/35.17/35.26); **Q4_K v3 11.82 tok/s** (runs 11.82/12.21/11.75).
Prefill 17.0 vs 46.1 tok/s. Full log: `verify_q4k.log` in worktree root
(harness `VERIFY_Q4K DONE`, exit-clean). RSS (Q4_K run, `/usr/bin/time -v`):
max RSS 349,436 KiB (~341 MiB).

## Gaps / findings

1. **Perf**: v3 decode (median 11.82 tok/s) is ~3.0× slower than the Q8_0
   control (median 35.17 tok/s) in this build — the native Q4_K kernel is
   correctness-first
   (per-sub-block broadcast + FMA); Q6_K range is scalar-unpack. No perf
   claim is made; optimization is follow-up work, not a correctness blocker.
2. **Mixed-tag support**: loader rejects non-homogeneous v3 by design
   (fixed-stride walk). True mixed Q4_K_M verbatim support would need
   per-tensor strides (WS2/Wave-2 decision); `--requantize-q4k` is the
   supported path to a loadable artifact today. Quality cost is negligible
   (corr 0.997 vs source floats).
3. **Tokenizer source**: blob comes from HF `tokenizer.json`, not GGUF
   metadata (GGUF carries tokens/merges too, but the loader contract is the
   `export_weights` blob; both describe the same GPT-2 BPE vocab).
4. Medians above were measured idle-gated (load1 0.18–0.19 at run starts,
   serial, one benchmark at a time) but the host shared the coordinator's
   other delegates in the background (load5 0.36–0.45); treat ±10% as noise
   and re-measure serially at merge time if a perf claim is needed.
