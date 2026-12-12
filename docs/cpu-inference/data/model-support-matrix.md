# Model support matrix

Registry snapshot written by WS13 on 2026-12-12 from the `.asmbin` header
parse (magic, version, dim, hidden, layers, heads, kv_heads, head_dim,
vocab, ctx_max, eos, bos, pad, flags) and the gate/bench reports cited per
row. Machine-readable twin:
[`../progress/models.json`](../progress/models.json). n/r = not recorded in
any benchmark artifact (no sourced measurement exists).

**Perf honesty up front.** Three rows carry real measurements, all
historical and none produced by WS13: the two Q8_0 rows come from the
clean-host November 2026 run (`qwen3-1.7b-bench.tsv`), and the Q4_K row
from the WS1 worktree harness (`native-q4k-report.md`). The SmolLM2 row
has no perf measurement at all — its gate ran under load ≥0.8 and made no
timing claim. All four supported rows still need a serial re-measure on
current `main` before their numbers are quoted as current performance.

## Supported models

| Model | Params | Arch | Quant | Size (bytes) | Ctx | QK-norm | Status | Gate result | Perf (measured) |
|---|---:|---|---|---:|---:|---|---|---|---|
| Qwen3-0.6B | 596M (0.6B) | qwen3 | Q8_0 | 643,469,504 | 4096 | yes | supported | README parity: FAST_Q8=0 cos 1.000000000 vs Python ref; FAST_Q8=1 cos 0.9996517, 64/64 greedy vs PyTorch FP32. Legacy v2 artifact runs via fallback specials (WS4 Gate 4) | **Measured 2026-11-27, 4T, idle:** decode **33.82** tok/s, prefill **44.86** tok/s (`qwen3-1.7b-bench.tsv`, median of 3). Historical; re-measure on current main |
| Qwen3-0.6B | 596M (0.6B) | qwen3 | Q4_K (v3, homogeneous) | 345,477,376 | 4096 | yes | supported | WS1 export audit: kind table `0x2AAA`, embed corr 0.9973 vs GGUF floats; kernel unit PASSED; greedy EOS-terminated coherent. Artifact in WS1 worktree lineage — confirm the main-tree copy is the WS1 export, not the weaker predecessor (embed corr 0.970) | **Measured 2026-12-12, WS1 worktree, 4T:** decode **11.82** tok/s, prefill **17.0** tok/s (medians of 3, load1 0.18–0.19; report warns ±10%, re-measure serially at merge) |
| Qwen3-1.7B | 1,721M (1.7B) | qwen3 | Q8_0 | 1,838,448,832 | 4096 | yes | supported | Native-path compatibility: loads/runs on unmodified `build/asm-llm`, coherent English. **No numeric logits gate** (max_abs/cosine/greedy-vs-ref) exists for this artifact in the sources — the 9/10 QA score was llama.cpp Q4_K_M, not this engine | **Measured 2026-11-27, 4T, idle:** decode **9.42** tok/s, prefill **11.69** tok/s (median of 3). Historical; the 4.16 tok/s figure inside `qwen3-1.7b-native.md` is superseded by its own banner |
| SmolLM2-360M-Instruct | 362M (0.36B) | llama (no q/k norm) | Q8_0 | 393,537,280 | 4096 | no | supported-in-worktree (`ws4-noqk`, not yet in main `models/`) | WS4 real-weights gate PASS: FAST_Q8=0 max_abs 3.03e-05, cos 1.000000000, greedy 8/8; chat `[1,4093,…]` stops on eos 2; Qwen3 regression byte-identical | n/r — correctness-only gate under load ≥0.8; the "~12–18 tok/s" smoke impression in the report is explicitly not a benchmark |

Header facts behind the table (all four artifacts): Qwen3-0.6B — dim 1024,
hidden 3072, 28 layers, 16/8 heads, head_dim 128, vocab 151936, eos 151645,
bos 151643; flags 7 (v2 Q8_0) and 11 (v3 Q4_K, TIED|QK_NORM|KQUANT).
Qwen3-1.7B — dim 2048, hidden 6144, 28 layers, 16/8, head_dim 128, vocab
151936, flags 7 (v2). SmolLM2-360M — dim 960, hidden 2560, 32 layers, 15/5,
head_dim 64, vocab 49152, eos 2, bos 0, flags 21 (TIED|FP16|SPECIALS, QK-norm
bit clear), v2. Exact parameter counts in `models.json` are derived from
these dims (tied embedding + per-layer matrices + norms), not copied from
any doc.

## What is not supported and why

| Model / artifact | Arch | Why llmasm cannot run it | Evidence |
|---|---|---|---|
| LFM2-350M (incl. LFM2.5-350M) | lfm2 | Not a plain transformer: 16 hybrid layers (10 double-gated convolution blocks + 6 GQA blocks). The Qwen3 exporter cannot export it and the loader cannot load it; llama.cpp-only | `lfm2-350m-assessment.md` verdict (`Architectural caveat`); `choosing-cpu-models.md` §7a/7b |
| Gemma 3 270M | gemma3 | Not implemented: different norm/tensor layout from plain Qwen3 dense; Path B (llama.cpp) only. No llmasm export attempt documented | `choosing-cpu-models.md` §6 and §7a. The pre-existing registry's "(sliding window / dual norms)" wording was dropped — the sources read only support "different norm/tensor layout" |
| MiniCPM5-1B | llama (listed) | **Not investigated for llmasm.** Listed as `llama` arch (24L, head_dim 128) and measured only under llama.cpp (25.77/55.09 tok/s Q4_K_M). No export attempt, layout probe, or gate against the WS4 no-QK path exists in the sources, so no specific blocker is asserted | `choosing-cpu-models.md` §7a/7b only |
| Qwen3-1.7B Q4_K_M GGUF as shipped | qwen3 | Mixed Q4_K + Q6_K matrices; the v3 loader demands one homogeneous kind for every matrix including embed (fixed-stride walk). Use the exporter's `--requantize-q4k` mode, which emits a homogeneous all-Q4_K artifact | `native-q4k-report.md` format contract; `ws6-gguf-layout-probe.json` (0.6B Q4_K_M: `homogeneous_tags=false`). Caveat: the probe file contains only the 0.6B GGUFs — the 1.7B GGUF itself was not probed in the sources read |
| SmolLM2 Q4_K_M GGUF | llama (no q/k norm) | dim 960 is not a multiple of 256, which the v3 packed path requires for dim/hidden/q_dim. The proven SmolLM2 route is v2 Q8_0 (row above) | `ws4-gate-report.md` §3/§7 ("blocked by dim=960 %256"); `native-q4k-report.md` format contract |
| Qwen3.5-0.8B | qwen3_5_text | Not implemented and not exported: a qwen3_5 design (24L, head_dim 256, 248K vocab, 262K ctx), outside both supported recipes (qwen3, llama-no-QK-norm). llama.cpp-only measurement: 20.48 decode / 77.43 prefill tok/s Q4_K_M — slowest of the sub-0.6B set here | `choosing-cpu-models.md` §7a/7b and §7 closing paragraph |

## Engine capability summary

- **llmasm** (`build/asm-llm`): arch `qwen3` (QK-norm) and llama-family
  without q/k norm (proven for SmolLM2-360M only, in the `ws4-noqk`
  worktree); header v1/v2/v3; quants Q8_0 (v1/v2), Q4_K homogeneous packed
  (v3). Q5_K/Q2_K/Q3_K appear in the pre-existing registry's engine block
  but no gate report in the sources read verifies them per-quant — treat as
  claimed, not gated. Chat templates come from header specials (WS5) with
  hardcoded Qwen3 fallback constants for legacy artifacts.
- **llama.cpp**: binary absent on this host (WS14 fetching a prebuilt
  release). The November llama.cpp numbers cited in the docs are archival
  and cannot be reproduced here until WS14 lands.

## Gaps and contradictions found while sourcing this registry

1. **Pre-existing `models.json` byte counts were wrong for three of four
   artifacts** (0.6B Q8_0 off by 28,672 B; 0.6B Q4_K off by 80 B; 1.7B Q8_0
   off by ~95 MB). All corrected to the authoritative header parse, which
   agrees with the reports. The 1.7B entry also said "1.8G on disk" against
   its own wrong number.
2. **Unsourced correctness string dropped:** the old registry claimed
   "max_abs 0.50, cos 0.999735, greedy 8/8" for Qwen3-0.6B Q8_0; no source
   read states those figures for that artifact. Replaced with the README's
   sourced parity numbers.
3. **Two incompatible Q8_0 control measurements for 0.6B:** 33.82 decode /
   44.86 prefill (Nov TSV, 34-token prompt) vs 35.17 / 46.1 (WS1 harness,
   23-token prompt, Dec). Close, but different harnesses — do not merge
   them into one figure.
4. **`choosing-cpu-models.md` is partly stale:** §6 still says the loader
   is "Q8_0-only" and §7 says only Qwen3-0.6B can run on `build/asm-llm` —
   both superseded by WS1 (v3 Q4_K) and WS4 (SmolLM2 no-QK gate). Its llama
   §7a row for SmolLM2 ("llama-arch only") likewise predates WS4.
5. **SmolLM2 artifact path was malformed** in the old registry
   (`models/gguf/../worktrees/ws4-noqk/...`); replaced with the
   authoritative absolute worktree path.
6. **"Which rows have measured perf?"** — not "likely none": the November
   TSV is a real clean-host artifact for both Q8_0 Qwen3 rows, and WS1
   measured Q4_K in its worktree. What remains unmeasured: SmolLM2 (any
   perf), Qwen3-1.7B numeric correctness gate under asm-llm, and everything
   on current `main` post-merge.

## What the coordinator should run next

1. Serial idle-host re-benchmark (median of 3, load recorded) of all four
   supported artifacts on current `main` — in particular to confirm the
   WS1 Q4_K artifact in `models/` is the strong-quantizer export
   (embed corr 0.9973) and not the predecessor main-tree copy (0.970).
2. Promote the SmolLM2 artifact out of the `ws4-noqk` worktree (or export
   fresh on main) and run its first real perf measurement + a numeric
   prefill-logits gate on the promoted copy.
3. A numeric correctness gate for Qwen3-1.7B Q8_0 under asm-llm
   (max_abs/cosine/greedy vs `verify_ref`), since today only coherent
   output is documented.
4. Probe the Qwen3-1.7B Q4_K_M GGUF with the WS6 layout prober to confirm
   the mixed-type claim for that specific file (the probe JSON in-tree
   covers only the 0.6B GGUFs today).
5. Once WS14 lands a llama.cpp binary, re-run the head-to-head numbers;
   until then the November llama.cpp figures stay archival.
