# Muse assignment — non-engine components (do not touch coordinator's engine files)

Date: 2026-12-18
Base: current `main` (includes the Wave 3/4 docs + dashboard snapshot commit and this file).
Owner: Muse (`muse-ember-1-1-free`).

## Worktree pin (read first)

- Create/use ONLY this worktree (if it does not already exist, create it from `main` with
  `git worktree add -b worktree-muse-nonengine /home/jon/.commandcode/worktrees/llm.asm/muse-nonengine main`):
  **`/home/jon/.commandcode/worktrees/llm.asm/muse-nonengine`**
- Branch: **`worktree-muse-nonengine`**
- **NEVER write to `/home/jon/code/withcursor/llm.asm` (coordinator's main tree) or to any other
  worktree** (`ws26-mixed`, `ws28-q4k`, etc.). The coordinator and other subagents are actively
  editing engine files in other worktrees.
- Read-only references (use absolute paths): the committed docs in your worktree; local GGUF /
  asmbin models at `/home/jon/code/withcursor/llm.asm/models/` (read-only; do not modify).

## File ownership

### You OWN and may edit/create ONLY these paths (inside your worktree)
- `dashboard/**` (all source, scripts, `package.json`, `README.md`, `dist/index.html`,
  `src/data/*`)
- `scripts/bench_suite.py`
- `mcp-servers/bench-analysis/**`
- `scripts/export_weights.py`
- `scripts/lora_merge_probe.py`
- `scripts/test_lora_export.py` (new)
- `MUSE_REPORT.md` (new, at worktree root)

### Coordinator/other subagents own — ABSOLUTELY DO NOT TOUCH
- `shared/**` (all `.asm` and `.inc`, including `constants.inc`, `transformer.asm`,
  `matmul.asm`, `threads.asm`, `math.asm`, `tokenizer.asm`, `syscalls.asm`)
- `01-qwen3-inference/**`, `02-baremetal-os/**`, `03-minigpt-train/**`
- `Makefile`, root `README.md`, `plan.md`, `safety_assessment_plan.md`
- `scripts/export_gguf.py`, `scripts/verify_ref.py`, `scripts/verify_q4k.py`,
  `scripts/verify_os.py`, `scripts/verify_train_ref.py`, `scripts/gguf_import.py`,
  `scripts/gguf_layout_probe.py`, `scripts/test_k123.py`, `scripts/test_math.py`,
  `scripts/test_q4k.py`, `scripts/test_ws5.py`, `scripts/bench-cpu-decode.sh`,
  `scripts/bench-official-default.sh`, `scripts/eval-small-models.sh`,
  `scripts/render_dashboard.py`
- `docs/cpu-inference/**` (all docs, design/sketch files, `progress/*.json`, including
  `progress/models.json`, `bench-llmasm.json`, `bench-llamacpp.json`, `top5.json`) — write
  your findings in `MUSE_REPORT.md` instead; the coordinator folds them into docs.
- `models/**`, `build/**`, `data/**`, `.git/**` history rewriting

If a task seems to need a change outside your owned paths, **stop and report it as a blocker**
rather than editing it.

## Rules

1. Use **absolute paths** for all file tools inside your worktree. If a file tool refuses a path
   (outside project scope), fall back immediately to a shell heredoc:
   `cat > /home/jon/.commandcode/worktrees/llm.asm/muse-nonengine/<path> <<'EOF' ... EOF`.
   Never stop just because a path tool refused; work around it and note it.
2. **No timed benchmark runs** and never run two benchmarks at once. The coordinator is the
   single timing owner; other subagents are using the host concurrently, so any timing would be
   invalid. You may run unit tests, type checks, builds, and parser/mock tests.
3. No model downloads, no package installs that need network unless strictly necessary and small
   (prefer existing `dashboard/node_modules` if present; if `pnpm install` is needed and offline
   fails, report it). Do not delete files; do not rewrite git history; do not push.
4. Commit your work on your branch in logical commits (`git add <owned paths>`, `git commit`).
   Do not stage files outside your ownership.
5. Verify before claiming done: record the exact commands and results for every task.

## Tasks (in priority order)

### 1. Dashboard v2 audit/parity fixes
Read first (committed in your worktree):
- `docs/cpu-inference/data/ws15-fast-audit.md`
- `docs/cpu-inference/data/ws16-deep-audit.md`
- `docs/cpu-inference/progress/dashboard-format.md`
- `dashboard/src/**`, `dashboard/scripts/sync-data.mjs`, `dashboard/package.json`

Fix the P0/P1 problems the audits found, at minimum:
- `src/data/generated.json` / `dist/index.html` must be generated from the JSON files in
  `docs/cpu-inference/progress/` (models, bench-llmasm, bench-llamacpp, top5, agent-runs,
  tokens, estimates) — never hardcoded data in components. Currently the committed
  `generated.json` must be regenerated and checked to contain the 10 llmasm + 8 llama.cpp runs
  (if the progress JSONs have changed since, sync from disk).
- Latest-row regression: a workstream whose last row is a `lesson` row must still render its
  real status/p50/p90/token/wall lines; do not show `n/r` because the last row is a lesson.
- Restore/verify the estimation semantics from `dashboard-format.md` (Bayesian predictive p90
  display, wave badges, per-card status/definitions/token usage/actuals list, shared lessons).
- Keep/verify the added Models + Benchmarks tabs, mobile compatibility/drawer, stopwatch active
  vs offline accounting.
- Run `node scripts/sync-data.mjs` (or the package's sync script), `pnpm exec tsc --noEmit`, and
  the Vite build to regenerate `dashboard/dist/index.html`; fix errors. Verify the built HTML
  contains data-derived content, not empty bench arrays.
- Update `dashboard/README.md` if commands/behavior changed.

Acceptance: `tsc --noEmit` passes; `dist/index.html` builds and reflects the progress JSONs;
`MUSE_REPORT.md` lists audit findings fixed and any remaining P0/P1 with reasons.

### 2. Benchmark suite + bench-analysis MCP upgrade
Read `docs/cpu-inference/benchmarking-guide.md` and `mcp-servers/bench-analysis/` plus
`scripts/bench_suite.py`.

Fix the open benchmark issues:
- Reconcile the smoke-battery timeout with the 120 s/model budget (the 45 s hard cap previously
  timed out the smoke battery and the whole profile exceeded design intent). Make timing/budget
  deterministic and report per-phase timings; keep official tools (`llama-bench`,
  `llama-perplexity`) as the default for the default profile.
- Keep the single-owner lock (`.bench-lock` / stale handling) and load gate; make sure the
  default thread profile stays 4 (single count) where appropriate.
- Harden parsing/error handling (missing binary, malformed output, partial run), and keep
  persisted rows consistent with `docs/cpu-inference/progress/benchmark-findings.jsonl` schema
  without modifying that data file in this task.
- Add/maintain lightweight unit tests with mocked command output (no real benchmarks); run
  `python3 -m py_compile` and your tests.
- Update `mcp-servers/bench-analysis/README.md` if present or explain usage in
  `MUSE_REPORT.md`.

Acceptance: tests pass without running timed benchmarks; report exact commands/results and
what remains for the coordinator's serial timing run.

### 3. LoRA merge-at-export (`--adapter-dir`)
Read `docs/cpu-inference/data/lora-probe-report.md`, `scripts/lora_merge_probe.py`, and
`scripts/export_weights.py`.

Implement merge-at-export in `scripts/export_weights.py`:
- Add `--adapter-dir DIR` (PEFT safetensors layout: `base_model.model.<target>.lora_A.default.weight`
  / `lora_B...`, `adapter_config.json` with `r`/`lora_alpha`, optional `alpha_pattern`;
  accept missing `.default` segment). Reuse the validated discovery/merge logic from
  `scripts/lora_merge_probe.py` (you may refactor/share it; keep the standalone probe working).
- Merge in float32 (`W + (alpha/r) * B @ A`, with float64-ideal check), **before** Q8_0
  quantization/row-splitting; no runtime adapter; no new format fields.
- Preserve untouched default behavior exactly when `--adapter-dir` is absent (byte-identical
  exports). Fail loudly (non-zero exit) on unpaired A/B, rank mismatch, multiple named adapters,
  missing config, unsupported `use_rslora=true` (or handle per PEFT formula if unambiguous —
  otherwise refuse loudly per probe), non-LoRA tensors handled as explicit passthrough/error
  per probe. Do not require `torch`/`peft`; numpy + existing safetensors readers only.
- Add `scripts/test_lora_export.py`: synthetic adapter + tiny base exported through the real
  export path with and without `--adapter-dir`; verify default unchanged, merged weights match
  float64 ideal within tolerance, CLI exits cleanly; run it.
- Append a short usage section to `MUSE_REPORT.md` (file format, example command, caveats).

Acceptance: `python3 scripts/test_lora_export.py` passes; existing exporter smoke remains
unchanged without the flag; report commit hash and test output.

## Deliverable / final report

End with a concise report (also write it to `MUSE_REPORT.md` in your worktree):
1. Files changed/added (by task)
2. Commit hash(es) on `worktree-muse-nonengine`
3. Exact verification commands + results per task
4. What was NOT done / blockers / residual risks
5. Any permission/path workarounds used

Do not report "permission denied" as final status — use the heredoc fallback and finish the
work. Do not touch paths outside the owned list above.
