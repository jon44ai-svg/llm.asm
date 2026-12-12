# Wave 3 — dashboard, benchmarks, model coverage (2026-12-12)

User request (verbatim intent): dashboard tab listing supported models + results;
upgrade benchmarks; continue future waves; stopwatch on agent runtimes excluding
offline time; improve dashboard UI/UX and make it TypeScript-native (React +
Mantine allowed); mobile compatibility; separate dashboard work from llmasm work;
top-5 LLMs runnable with llmasm vs llama.cpp compared on a dashboard tab.

## Workstreams

| WS | Scope | Owner | Deliverable |
|----|-------|-------|-------------|
| WS11 | Benchmark suite upgrade + single-owner timing runs (llmasm) | subagent | `scripts/bench_suite.py`, `progress/bench-llmasm.json` |
| WS12 | Dashboard v2 app (React+Mantine+TS+Vite, tabs, mobile, stopwatch) | subagent | `dashboard/` package, single-file `dist/index.html` |
| WS13 | Model support matrix + per-model results | subagent | `progress/models.json` |
| WS14 | llama.cpp prebuilt fetch + llama-bench runs + top-5 comparison | subagent | `progress/bench-llamacpp.json`, `progress/top5.json` |
| WS15 | Stopwatch/offline accounting | coordinator | `progress/agent-runs.json` |

## Rules

- **Data in files, not in the app.** Every tab renders from JSON in
  `docs/cpu-inference/progress/`; the app never hardcodes results.
- **One timing owner.** WS11 owns all timed runs. WS14 prepares the llama.cpp
  binary and hands the path over; it must not run benchmarks concurrently.
  Lock: `progress/.bench-lock` (mkdir, stale after 90 min).
- **Dashboard is separate from engine code**: `dashboard/` package, own
  `package.json`, own build. No asm/exporter files touched by WS12.
- **Stopwatch honesty**: active time = delegate-reported running time; offline
  gaps excluded. Past launches are n/r (not reconstructable); WS11+ record
  `started_at`/`ended_at`.
- **Bench protocol**: 1 warmup + 3 reps, median, fixed 32-token prompt,
  greedy, `-n 64`, threads {2,4}, record loadavg, label `loaded` if loadavg≥0.5.
- **Comparison honesty**: quant must match per pair where possible; mismatched
  pairs carry `quant_match:false` and a visible warning in the UI.

## Still open from Waves 1–2 (carried forward)

WS2: embed-byte tag encoding decision, Q3_K hmask quirk, end-to-end tok/s.
WS3: real-file corr>0.99 gate, `gguf_import.TYPE_NAME` ids, first kernel target.
WS6: re-score after v3 freeze, tokenizer blob equivalence, unfused overhead.
WS7: real-adapter smoke, GGUF-LoRA naming check, exporter `--adapter-dir`.
WS8: clean idle re-run, smoke default policy, pin `mcp[cli]<2`.
WS9: disk-leg policy, §7.3/§7.4 checks.
WS10: fold WS1–WS9 learnings into docs after merges.
