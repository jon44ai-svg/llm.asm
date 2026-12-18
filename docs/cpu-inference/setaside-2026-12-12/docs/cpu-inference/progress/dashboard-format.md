# Agent progress dashboard — format and estimation protocol

Durable, append-only record for the 10-workstream program. The HTML dashboard
(`dashboard.html` in this directory) is a view; the JSONL files below are the
source of truth. Never rewrite history — append corrections.

## Files

- `docs/cpu-inference/progress/estimates.jsonl` — one row per estimate,
  per checkpoint, per workstream. Append-only.
- Same file, `"kind":"actual"` rows — recorded when a workstream finishes a
  phase: what actually happened, how long, how far off the estimate was, why.
- Coordinator (main session) owns merging; each delegate writes only its own
  worktree copy of an **updates file** (below) — coordinator appends verbatim
  to the main `estimates.jsonl` on collection. No delegate edits the main file
  directly (worktree isolation).

## Delegate updates file (each workstream)

Each delegate appends rows to
`<worktree>/docs/cpu-inference/progress/updates-<wsid>.jsonl`
(e.g. `updates-ws1.jsonl`) and includes the file's rows in its final report.
Row schema (one JSON object per line):

```json
{"ts":"2026-12-12T14:03:00Z","ws":"ws1","kind":"estimate|checkpoint|actual|lesson",
 "phase":"audit|finish|verify|report",
 "agent":"bg-7-c38ed503",
 "started_at":"2026-12-12T13:41:00Z",
 "elapsed_min":22.0,
 "est_min_p50":45,"est_min_p90":80,
 "done_frac":0.5,
 "blocker":null,
 "note":"one line: what changed since last row",
 "actual_min":null,"est_error":null,"error_cause":null}
```

Kinds:
- `estimate` — at brief start (prior) and whenever a material unknown resolves.
- `checkpoint` — progress heartbeat; `done_frac` is fraction of deliverable
  complete (0–1), `elapsed_min` wall-clock since `started_at`.
- `actual` — phase complete: `actual_min` = elapsed, `est_error` =
  `actual_min - est_min_p50` at that phase's start (signed minutes),
  `error_cause` = why the estimate was wrong (see taxonomy below).
- `lesson` — durable lesson for OTHER workstreams (shared knowledge):
  `note` must state observation, why it matters, and the rule to follow —
  same standard as `requests-log.md`. Coordinator folds lessons into the
  prior updates (below) and into `requests-log.md` when program-wide.

## Pessimistic estimates (the numbers the dashboard shows)

Every estimate states **p50** (median) and **p90** (pessimistic: 9/10 times
finish within it). The dashboard headlines p90. Priors at dispatch (before
any actuals, from handoff history): kernel finish work historically overruns
(1.7B export alone 113.66 s is compute, not agent time; the lost Q4_K delegate
ran 6.4+ min without a report). Treat any no-actuals estimate as weak-prior
and say so.

## Bayesian updating (how estimates improve)

Model: log-duration error ε = log(actual / p50-estimate). Assume ε ~ N(μ, σ²).

- **Prior** (no actuals yet): μ₀=0.35, σ₀=0.55 for asm/kernel phases
  (i.e. expect ~1.4× overrun, wide spread); μ₀=0.15, σ₀=0.45 for
  docs/probe/script phases (less unknown mechanics).
- **Phase class** is fixed at dispatch (`kernel|bench|probe|docs|prep`).
  Updates pool within class first, then program-wide if a class has <2 actuals.
- **Posterior**: with n actuals in the pooled class, sample mean m and
  precision-weighted shrinkage to the prior:

  μ_post = (n·m/σ² + μ₀/σ₀²) / (n/σ² + 1/σ₀²), with σ² = pooled sample
  variance floored at 0.04, capped at 0.64.

- **Predictive p90** for a new phase with p50-estimate E remaining:
  p90 = E · exp(μ_post + 1.28·√(σ² + σ₀²/(n+1))).
  As n grows, the correction factor converges to exp(μ) and the interval
  narrows — the dashboard shows n, μ_post, σ, and the factor so the math is
  auditable, never a bare number.
- Every `actual` row MUST name its `error_cause` from this taxonomy so the
  update is interpretable, not just numeric:
  `unknown-mechanics` (didn't know the system), `shared-file-collision`,
  `host-contention` (benchmark/load gating), `oracle-mismatch` (correctness
  loops), `missing-input` (file/tokenizer/adapter absent), `scope` (brief
  bigger than read), `infra` (delegate/tool failure), `accurate` (within
  ±15%).
- **Lesson propagation**: a `lesson` row naming a cause (e.g. `missing-input`)
  raises μ₀ for phases sharing that cause until an actual refutes it. The
  coordinator records these prior adjustments in this file's changelog below.

## Changelog of priors

- 2026-12-12 dispatch: priors as above; no actuals yet. Bubble-sort of
  evidence expected: WS10/docs and WS9/gate likely finish first and give the
  first (low-variance class) actuals; WS1 kernel finish is the long pole and
  gates WS2/WS4/WS5 implementation phases.
