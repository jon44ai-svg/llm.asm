# Integration plan — Wave 4 parallel dispatch (2026-12-18)

Status: coordinator plan for merging 12 worktrees dispatched 2026-12-18.
Base commit: `398ec5d` (local `main`; fork branch `wave3-local-state`).
No benchmark was running when this plan was written; timing stays serial and
idle-gated after all engine merges.

## Dispatched workstreams

| WS | Worktree | Branch | Owns (engine/progress/docs) | Primary gate |
|----|----------|--------|-----------------------------|--------------|
| WS26 | `ws26-mixed` | `worktree-ws26-mixed` | `shared/constants.inc`, `shared/transformer.asm`, `scripts/export_gguf.py`, `scripts/verify_ref.py`, `scripts/test_ws26.py` | Mixed Q4_K_M loads; oracle cos; homogeneous back-compat |
| WS28 | `ws28-q4k` | `worktree-ws28-q4k` | `shared/matmul.asm`, `shared/threads.asm`, `shared/constants.inc`, Q4_K tests | INT8 Q4_K vs FP32 oracle; FAST_Q8=0 unaffected |
| WS20 | `ws20-lfm2` | `worktree-ws20-lfm2` | engine + exporter for LFM2 conv/attention kinds | G0 probe facts; LFM2.5 raw-token gate |
| WS22 | `ws22-gemma3` | `worktree-ws22-gemma3` | engine + exporter for Gemma3 | G0 probe; raw-token oracle gate |
| WS24 | `ws24-minicpm5` | `worktree-ws24-minicpm5` | untied lm_head format/loader/exporter | MiniCPM5 probe; untied head oracle gate |
| WS25 | `ws25-qwen35` | `worktree-ws25-qwen35` | Qwen3.5 probe/design (+ feasible slice) | Exact GGUF facts; effort estimate |
| WS27 | `ws27-smollm2-q4k` | `worktree-ws27-smollm2-q4k` | general-K / SmolLM2 native Q4_K_M | Native packed gate or evidence-backed blocker |
| WS29 | `ws29-fastq8` | `worktree-ws29-fastq8` | FAST_Q8 bisect/fix | Root cause; Qwen3 regression unchanged |
| WS30 | `ws30-progress` | `worktree-ws30-progress` | `progress/*.json`, `scripts/validate_progress.py` | Validator clean; registry matches artifacts |
| WS31 | `ws31-ws2-kquant` | `worktree-ws31-ws2-kquant` | Q5_K/Q2_K/Q3_K end-to-end | Synthetic fixtures + loader/exporter |
| WS32 | `ws32-docs-audit` | `worktree-ws32-docs-audit` | docs (except logs/progress) | Link/benchmark/support-claim audit |
| Muse | `muse-nonengine` | `worktree-muse-nonengine` | `dashboard/**`, `scripts/bench_suite.py`, `mcp-servers/bench-analysis/**`, `scripts/export_weights.py`, LoRA test | `tsc --noEmit`, Vite build, mocked suite tests, LoRA test |

Every brief pins its absolute worktree, forbids main-tree writes, forbids timed
benchmarks, and requires committed evidence (report + exact commands/results).

## Merge order (conflict-aware)

1. **WS28** (kernel-only) — smallest shared surface; establishes INT8 Q4_K.
2. **WS26** (mixed v3) — format/loader foundation for Q4_K_M; merge after WS28
   because both touch `constants.inc`.
3. **WS24** (untied head) — depends on WS26 flag/offset conventions; resolve
   `constants.inc`, `transformer.asm`, `verify_ref.py` conflicts by keeping both
   additive flags and pointer paths.
4. **WS27** (general-K / SmolLM2) — depends on WS26 mixed-kind decisions and
   WS28 kernel dispatch; resolve `matmul.asm`/`threads.asm` by keeping the
   general-K tail path separate from the INT8 fast path.
5. **WS31** (Q5_K/Q2_K/Q3_K) — loader/format conflicts with WS26/27; keep WS2
   byte0 tag scheme orthogonal to the mixed flag.
6. **WS29** (FAST_Q8) — `matmul.asm`/`threads.asm` conflicts with WS28/27;
   rebase onto merged kernel and re-run bisect tests.
7. **WS20** (LFM2) then **WS22** (Gemma3) — largest `transformer.asm` branches;
   merge one at a time, run `make check` + feature gate after each.
8. **WS25** (Qwen3.5) — merge report/probe and any isolated additive code last
   among engine streams.
9. **Muse** — dashboard/bench/MCP/LoRA; `export_weights.py` may conflict with
   WS24's untied-head change; resolve manually and re-run `test_lora_export.py`.
10. **WS30** — refresh `progress/*.json` only after merged engine artifacts and
    verified gates exist; do not record unmeasured timings.
11. **WS32** — docs audit last, after support claims are final.

## Verification per merge

- `make check`, `make test-math` (FAST_Q8=1 and FAST_Q8=0), `make os-check`,
  `make train-check` where affected.
- Feature gate for the merged stream: oracle max_abs/cos + greedy token
  agreement on a short deterministic prompt; Qwen3-0.6B Q8_0 and homogeneous
  Q4_K regression outputs must remain identical (or documented tolerance).
- JSON/validator checks for WS30; `tsc --noEmit` + Vite build for Muse.
- Commit each integration separately with a message naming the workstream and
  the gate result.

## Timing protocol (after all merges)

- Single timing owner; no concurrent benchmarks; record `loadavg`; label runs
  `loaded` if loadavg ≥ 0.5; serial idle-gated runs only.
- Benchmarks to refresh: Qwen3-0.6B Q8_0/Q4_K (FAST_Q8=0/1), Qwen3-1.7B
  Q8_0/Q4_K, SmolLM2 Q8_0 (+ native Q4_K if WS27 lands), LFM2/Gemma3/MiniCPM5
  only if their gates pass; llama.cpp matched pairs where possible.
- Update `docs/cpu-inference/progress/*.json`, then dashboard sync (Muse
  pipeline), then WS32 docs claims.

## Known risks

- `shared/constants.inc`, `shared/transformer.asm`, `shared/matmul.asm`,
  `shared/threads.asm`, `scripts/export_gguf.py`, `scripts/verify_ref.py` are
  touched by 5+ streams; expect manual conflict resolution, not clean merges.
- 6 GiB RAM / 4-core host with 12 concurrent agents: builds/exports must stay
  memory-light; no timing is valid until the host is idle.
- WS22 (Gemma3) carries the largest unknown (Q4_0_4_4 dequant + SentencePiece
  tokenizer + SWA); WS25 (Qwen3.5) is investigation-first and may not produce a
  runnable artifact this wave.
