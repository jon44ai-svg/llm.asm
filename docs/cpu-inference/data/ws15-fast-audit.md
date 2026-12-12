# WS15 fast audit — dashboard / benchmark delivery

Date of audit: 2026-12-12. Scope: read-only checks of `dashboard/src/data/generated.json`,
`docs/cpu-inference/progress/top5.json`, `docs/cpu-inference/progress/models.json`,
`docs/cpu-inference/data/native-q4k-report.md`, `dashboard/pnpm-lock.yaml`,
`dashboard/pnpm-workspace.yaml`. No code was modified and no pnpm/npm/vite/node/git
commands were run (per brief); counts are from direct full-file reads plus grep
occurrence counts. JSON "parses" below means the complete file was read end-to-end
(opening `{` to closing `}` at line 2326) with balanced structure and no truncated
or malformed region observed — execution-based parsing was out of scope.

## Verdicts

| # | Check | Verdict |
|---|-------|---------|
| 1 | `generated.json` parses; keys `generatedAt, estimates, agentRuns, tokens, models, benchLlmasm, benchLlamacpp, top5` present | **PASS** — all 8 keys present, in that order, and no others. Anomalies in row content noted below. |
| 2 | `top5.json` `est_rss_mb` values are numbers; `quant_match` values counted | **PASS** — all 5 `est_rss_mb` values are unquoted JSON numbers. |
| 3 | `models.json` 4 supported models; byte counts vs `native-q4k-report.md` | **PASS with clarification** — 4 entries in `models[]` (3 × `supported`, 1 × `supported-in-worktree`); the only byte count quoted in `native-q4k-report.md` (Q4_K artifact) agrees exactly. Details below. |
| 4 | `dashboard/pnpm-lock.yaml` exists; `pnpm-workspace.yaml` `onlyBuiltDependencies: [esbuild]` | **PASS** |

## Check 1 — `dashboard/src/data/generated.json`

- Top-level keys (8): `generatedAt` = `"2026-12-12T20:14:08.915Z"`, `estimates`,
  `agentRuns`, `tokens`, `models`, `benchLlmasm`, `benchLlamacpp`, `top5`.
- Counts found:

| Section | Count | Detail |
|---------|-------|--------|
| `estimates` rows | **95** | grep count of `"ts":` = 95, all inside the `estimates` array (lines 3–1417). Includes verbatim duplicate rows — see Anomalies. |
| `agentRuns.agents` | **14** | `ws1`–`ws14`, one entry each. `ws1`–`ws10` status `done`; `ws11`–`ws14` status `queued`, `active_min` 0. Multi-launch sums check out (e.g. ws4: 31.4 + 46 + 177 = 254.4). |
| `tokens.agents` | **10** | `ws1`–`ws10` only (`ws11`–`ws14` absent). All `agent_type` = `muse-ember-1-1-free`; `input_tokens`/`output_tokens`/`cache_read_tokens`/`cache_write_tokens` are `null` for all 10; `actual_usd` = 0 for all 10. Auditor-summed `total_tokens` = 70,199,743. |
| `models.models` | **4** | `qwen3-0.6b-q8_0`, `qwen3-0.6b-q4k`, `qwen3-1.7b-q8_0`, `smollm2-360m-q8_0`. |
| `models.unsupported` | **6** | `lfm2-350m`, `gemma-3-270m`, `minicpm5-1b`, `qwen3-1.7b-q4_k_m-gguf`, `smollm2-q4_k_m-gguf`, `qwen3.5-0.8b`. |
| `benchLlmasm.runs` | **0** | Protocol block present; `runs` is `[]`. |
| `benchLlamacpp.runs` | **0** | Protocol block present; `runs` is `[]`. |
| `top5.models` | **5** | ranks 1–5, see Check 2. |

## Check 2 — `docs/cpu-inference/progress/top5.json`

- `est_rss_mb` (all JSON numbers, unquoted): rank1 `1048.7`, rank2 `764.5`,
  rank3 `2188.3`, rank4 `659.3`, rank5 `1561.4`. **PASS — 5/5 numeric, no expressions/strings.**
- `quant_match` values (5 models): `true` ×1 (rank 1 `qwen3-0.6b-q8_0`),
  `"near"` ×2 (rank 2 `qwen3-0.6b-q4k`, rank 5 `qwen3-1.7b-q4k`),
  `null` ×1 (rank 3 `qwen3-1.7b-q8_0`), `false` ×1 (rank 4 `smollm2-360m-q8_0`).
- `measurement.llmasm` and `measurement.llamacpp` are `null` for all 5 models in the source.

## Check 3 — `docs/cpu-inference/progress/models.json` vs `native-q4k-report.md`

`models[]` entries (4):

| id | status in `models.json` | `bytes` | Quoted in `native-q4k-report.md`? |
|----|------------------------|---------|-----------------------------------|
| `qwen3-0.6b-q8_0` | `supported` | 643469504 | No byte figure for this artifact in that report |
| `qwen3-0.6b-q4k` | `supported` | 345477376 | **Yes — 345,477,376 B (line 59–60): AGREE** |
| `qwen3-1.7b-q8_0` | `supported` | 1838448832 | No byte figure for this artifact in that report |
| `smollm2-360m-q8_0` | `supported-in-worktree` | 393537280 | No byte figure for this artifact in that report |

So, against `native-q4k-report.md` specifically: **1 agreement, 3 not comparable**
(the report quotes no `.asmbin` size for the other three artifacts).

For completeness, `models.json`'s own `notes` fields record the pre-existing
registry values those byte counts were corrected from (these old values appear in
`models.json`, **not** in `native-q4k-report.md`):

| id | old registry value (per `models.json` notes) | current `bytes` | difference |
|----|----------------------------------------------|-----------------|------------|
| `qwen3-0.6b-q8_0` | 643440832 | 643469504 | +28,672 |
| `qwen3-0.6b-q4k` | 345477296 | 345477376 | +80 |
| `qwen3-1.7b-q8_0` | 1932735283 | 1838448832 | −94,286,451 |
| `smollm2-360m-q8_0` | (no old byte value recorded; artifact path was corrected) | 393537280 | n/a |

## Check 4 — pnpm files

- `dashboard/pnpm-lock.yaml`: **exists** (listed in `dashboard/` directory).
- `dashboard/pnpm-workspace.yaml` (5 lines, complete):
  `packages: [.]` and `onlyBuiltDependencies:` with the single entry `- esbuild`.
  **PASS** — `esbuild` is the only built dependency listed.

## generated.json vs source files — mismatches / projections

No numeric mismatches were found between `generated.json` and the two source files
on the fields compared:

- **models**: `generated.models.{host, engines, models[4], unsupported[6]}` matches
  `models.json` values exactly, including all four `bytes` figures above and all
  statuses. The generated copy omits the source's top-level `schema`,
  `generated_at`, `updated_at` keys (projection, not a value mismatch).
- **top5**: all 5 model entries in `generated.top5.models` match `top5.json`
  exactly (ids, ranks, `sizes`, `est_rss_mb`, `quant_match`, null measurements),
  and the 5-item `gaps` list is identical. The generated copy omits the source's
  `schema`, `generated_at`, `host`, `method`, and `near_miss` (5 entries) keys.
- **bench**: no bench source file was in audit scope. `generated` bench `runs`
  are empty for both engines, consistent with every `measurement` field being
  `null` in `top5.json`.
- **Timestamps**: `generatedAt` = `2026-12-12T20:14:08.915Z` predates
  `top5.json`'s `generated_at` = `2026-12-12T21:45:00Z`, while `models.json`'s
  `generated_at` = `2026-12-12T19:37:41.756679+00:00` predates `generatedAt`.
  Content nonetheless matches on all compared fields.

## Anomalies (factual observations)

1. **Duplicate estimate rows in `generated.json`** (95 rows total includes repeats;
   auditor count of distinct row contents = 82):
   - The 4-row `ws5-prep-redispatch` block (generated lines 324–395) repeats verbatim
     at lines 793–864 and again at lines 937–1008 (3 occurrences total).
   - The 4-row `ws5-impl` block (lines 865–936) repeats verbatim at lines 1009–1080.
   - The `ws4-prep-redispatch` prep `actual` row (lines 306–323) repeats verbatim
     at lines 1153–1170.
   Total: 13 rows beyond first occurrence. The source `estimates.jsonl` was not in
   audit scope, so whether the duplication originates in the source or the generator
   cannot be attributed from this audit.
2. **Heterogeneous estimate row schema**: rows from the provisional coordinator set
   carry the full field set, while the `ws4` tail rows (from line 1171 onward) carry
   only `ts/ws/kind/phase/note` plus occasional `actual`/`actual_min`/`error_cause`.
3. **Empty benchmark sections**: both engines report `runs: []` and all top5
   measurements are `null` — the dashboard bench views have no data to render yet.
4. **Coverage asymmetry**: `agentRuns` covers `ws1`–`ws14` but `tokens` covers only
   `ws1`–`ws10` (`ws11`–`ws14` are `queued` with `active_min` 0 in `agentRuns`).
