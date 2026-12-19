# User requests and decisions log

Durable record of explicit user requests/decisions for the CPU-inference work.
Append new entries; do not rewrite history. Dates are local (Edmonton).

## Standing preferences

- **record requests in md files** (2026-12-11): user explicitly asked that requests
  be recorded in Markdown files in the repo, not only in chat. This log is that
  record. Observation: chat context gets compacted; files persist. Rule: every
  user request/decision gets a dated entry here the turn it arrives.
- **no link checking unless asked** (2026-12-10): "you do not need to check for
  broken links in the future. remember this in user decisions." Also recorded in
  taste. Do not run markdown link scans unprompted.
- **do not delete without listing + confirmation** (ongoing): before any deletion,
  list exact candidate paths/sizes and get explicit approval; when asked to clean
  up, prefer recording a manifest and leaving files in place. Applied: shards
  deleted only after explicit "you can delete shards"; unused GGUFs explicitly
  **kept** ("keep unused ggufs for now").

## Dated entries

### 2026-12-11 — Benchmark budget, better suite by default, llmasm extension

User verbatim intent:
> "remember to record my requests in md files. i want to update llmasm to support
> the models that could be useful. also use the better benchmark suite by default.
> current budget is 2 minutes per model on 3 thread counts x 3 reps. also record
> how long it took to create .asmbin file, and which parts of the project are
> bottlenecked by runtime vs code."

Decisions recorded:
1. **Benchmark default = official suite, 120 s/model budget, 3 thread counts ×
   3 reps.** Thread counts for this 4-core box: 2 / 4 / 8 (8 included to keep the
   saturation point visible; previously established more threads ≠ better under
   RAM pressure — an idle-host control must accompany results).
2. **Extend `llmasm` to support useful models** — prioritized candidates are the
   models already measured and worth running natively: Qwen2.5-0.5B (shares
   Qwen3 specials), SmolLM2-360M (best sub-0.6B battery score), and Qwen3-4B
   (shape-legal, likely needs no code). LFM2.5/Gemma/Qwen3.5 remain out (different
   backends). See `llmasm-extension-plan.md`.
3. **Record `.asmbin` creation time**: 1.7B export elapsed **113.66 s**
   (`data/qwen3-1.7b-native.md`). 0.6B export time was not separately timed this
   session; do not invent one.
4. **Record runtime-vs-code bottlenecks** in `llmasm-extension-plan.md` §4.

### 2026-12-11 — MCP for HF analysis (replaces shell heredoc)

User supplied a `python3 - <<EOF` snippet fetching HF config/tokenizer/
generation_config for SmolLM2-360M-Instruct and Qwen2.5-0.5B-Instruct, then asked
to turn it into an MCP, and specified **"use fastmcp if thats the best practice.
check uv as well"**.

Outcome: `mcp-servers/hf-analysis/` FastMCP stdio server (uv-managed,
`mcp[cli]>=1.9,<2`), registered project-scope in `.mcp.json` as `hf-analysis`.
Tools: `analyze_model`, `analyze_models`, `llmasm_compatibility`,
`list_special_tokens`. Verified live:
- Qwen3-0.6B → `shapes_ok`
- SmolLM2-360M → `needs_code` (head_dim derived 64; no QK-Norm; **specials are
  ids 1/2, not Qwen's 151644/151645** — chat template differs)
- Qwen2.5-0.5B → `needs_code` (head_dim derived 64; no QK-Norm; **specials match
  Qwen3 exactly: im_start 151644, im_end 151645, eos [151645,151643]**)

Note: the original heredoc execution was denied by the user in the harness;
the MCP path is now the sanctioned way to run this analysis. Use it instead of
shell snippets for HF metadata.

### 2026-12-11 — Fine-tuning, `.asmbin`, "was llmasm useful", more-storage models

User asked: fine-tune/distill LFM2.5? transform any to `.asmbin`? was llmasm
actually useful? which models with more storage? Answered in
`finetuning-and-asmbin.md` and this log:
- LFM2.5 fine-tune: yes (Base checkpoint, Unsloth/TRL recipes; `lfm1.0` licence);
  distill: possible but pointless vs running 1.7B.
- `.asmbin`: only Qwen3 dense (0.6B, 1.7B verified; 4B likely); ≤4B tier is what
  more *disk* buys — 8B+ needs more *RAM*.
- llmasm: useful as research/reference (fastest Q8_0 kernel, proved scaling);
  not a production engine (Q8_0-only, Qwen3-only).

### 2026-12-11 — Timing / concurrency / official benchmarks question

User asked how long benchmarking takes, whether it can run concurrently, and how
to improve benchmarks to use official ones. Answered in `benchmarking-guide.md`
with **measured** durations (native sweep 44.7 s; llama-bench profiles ~4 s and
~9 s at 0.6B) and the hard rule: **never two benchmarks at once on this box**
(three corruptions observed this session). That guide's "official" recommendation
is now superseded by the 120 s/model budget entry above, which this log records
as the current default.

### 2026-12-11 — Support newer Qwen generations and GGUFs

User verbatim intent:
> "great. i want to support the newer models specifically qwen3.8, q4, q3/2/1 and ggufs"

Interpretation recorded explicitly (shorthand is ambiguous):
- **Model generations**: Qwen3.8 and Qwen4 are generation names; `q3/2/1` was
  initially read as Qwen3/2/1 generations.
- **GGUF support**: `llmasm` should be able to consume GGUF-family model files,
  including low-bit Q1/Q2/Q3/Q4/IQ quants where published.

**Correction (same turn, user):** “not qwen1/2/..., but quantized to 1/2/... bits”
— so `q3/2/1` and `q4` mean **bit-width quantization levels** (Q1/Q2/Q3/Q4-class
GGUF quants, including IQ variants where published), not Qwen1/2 model
generations. Qwen3.8/Qwen4 remain generation names. Scope is therefore:
GGUF import + low-bit quant support (1–4 bit class) for the models `llmasm`
can actually run, with 3.8/Qwen4 still gated by architecture/RAM/main-GGUF
availability above.

**Second correction (same day, user):** “why do you want to use dequantizers?
is that what i meant?” — No: offline dequantize-to-float→requantize-Q8_0 is
only an interim validation/converter path, not the goal. The goal is **native
low-bit runtime support**: weights stay 1–4-bit in memory and block
scales/mins (and nibble/codebook unpacking) are applied fused inside the
matvec kernel. A converter that expands everything to Q8_0 would technically
run GGUF weights but throws away the size/speed benefit of low-bit quants, so
it must not be presented as “support”. GGUF parsing work remains useful; the
Q8_0 exporter target does not.

Known blockers at time of request (verified earlier, `future-qwen38-qwen4.md`):
Qwen3.8-27B is hybrid/linear-attention with head_dim 256 and intermediate
17408 (> `Q8_MAX_K` 16384); Qwen4-35B-A3B is MoE with only mmproj published and
no main GGUF; both exceed this box's 6 GiB RAM at every published quant.
Therefore “support” is recorded as a staged engineering goal: (1) GGUF import
for already-supported dense models, (2) generic Llama-family branch
(Qwen1/2/3 dense), (3) 3.8/Qwen4 kernels only if/when a main GGUF and enough
RAM exist. Do not claim 3.8/Qwen4 run on this machine until measured.

### 2026-12-11 — MCP must persist dated findings

User verbatim intent:
> "does the mcp persist findings? if not, it should. and include the date of findings as well"

Outcome: hf-analysis MCP now appends every tool result as a dated JSONL row to
`docs/cpu-inference/data/hf-analysis-findings.jsonl` (`timestamp` ISO-8601 UTC,
`tool`, `repo`, `findings`) and exposes `recent_findings`. Verified live:
timestamp `2026-12-11T23:23:18.911980Z` for Qwen2.5-0.5B-Instruct.

### 2026-12-11 — “aren’t you doing the same thing multiple times” (self-caught loop)

User flagged that I was repeating the same fix-test-fail loop (Q4_K/Q6_K
dequantizer offsets, benchmark script iterations, MCP client launches) instead
of stopping at the >3-times tripwire. Recorded as confirmed: the loop happened.
Corrective rule applied going forward: when a third near-identical
edit-test iteration is needed, stop and ask the user (with pros/cons/costs)
whether to package it as MCP/plugin/subagent/rethink — per the taste entry
recorded earlier the same day. Do not keep hand-iterating.

### 2026-12-11 — New agent type `muse-ember-1-1-free` (meta/muse-ember-1.1:free)

User verbatim intent:
> "create a new agent type: meta/muse-ember-1.1:free and use that one"

Outcome: created `.commandcode/agents/muse-ember-1-1-free.md` pinned to
`meta/muse-ember-1.1:free` (valid id per live model catalog; Kimi/GLM delegates
errored instantly twice each, 0 tokens — infrastructure failure, not task
failure). Smoke test passed (tools work, exact report contract returned).
Immediately delegated to it (background): native Q4_K kernel slice for `llmasm`
(.asmbin v3 + AVX2 kernel + exporter + verification harness + report).

Background-work preference also recorded this turn: if something can run in the
background and results aren't needed immediately, judge and do that instead of
blocking (taste entry). The bench-profile trim below follows it.

### 2026-12-10/11 — Earlier standing decisions (for completeness)

- CPU-only by default; GPU comparison on Windows because WSL has no `/dev/dri`.
- Real disk budget is Windows `C:` (~15 GB); WSL `df` (897 GB) is fiction.
- Persist findings to `docs/cpu-inference/` Markdown, thoroughly and explicitly.
- Subagent roster: Kimi K3.1 Pro (hard work) + GLM-5.3 Flash (bounded work);
  Muse/Luna temporarily disabled with config backed up.
- Two-tier delegation, parallelize independent work.

### 2026-12-12 — ~10 worktree subagents program (handoff follow-through)

User verbatim intent:
> "using many-around 10 subagents on their own worktrees to support more models,
> quants, loras, benchmark options. also write documentations, learn from the
> agent logs and chats"

Approved plan: `~/.commandcode/plans/cpu-inference-10-agent-worktrees.md`
(Wave 1 Q4_K-first; WS3/WS7/WS9 as prototype spikes; WS1 audits partials
before any rewrite). Sequencing is contention-driven because
`shared/constants.inc`, `shared/matmul.asm`, `shared/transformer.asm`, and
`scripts/export_weights.py` are shared hot files.

Coordinator log hunt for in-flight delegate `bg-8-1a2caa94`
(`muse-ember-1-1-free`, "Native Q4_K kernel slice"): found in parent session
`8b55dbf6` transcript at
`~/.commandcode/projects/home-jon-code-withcursor-llm-asm/8b55dbf6-075a-4aa4-b5da-240f24297945.jsonl`.
It has **no final report in the parent transcript** — last status
2026-12-12T00:01:19Z was still `running` (384422 ms), after which that session
switched to `/handoff`. Its work product survives on disk: in-tree diffs to
`shared/matmul.asm` (+596 v3 Q4_K/Q6_K lines), `shared/transformer.asm`
(v3 loader gate), `shared/threads.asm` (`tp_matmul_kquant`),
`shared/constants.inc` (v3 tags), plus scratchpad artifacts
(`kernels.asm.txt`, object files, `mixed.asmbin` 400,727,296 B). `make check`
passes on the current tree. **Missing: v3 exporter in
`scripts/export_weights.py`, `scripts/verify_q4k.py`, and
`docs/cpu-inference/data/native-q4k-report.md`.** Rule: audit and finish —
never duplicate-rewrite the kernel that is already there. Qwen2.5-0.5B is
demoted to a failure-case control for WS4 (see plan for the reasoning:
SmolLM2 `--raw` isolates the layout branch; Qwen2.5 adds no information on
success, only bisects on failure).

### 2026-12-12 — Session crash during 10-workstream Wave 1; recovery protocol

Coordinator session crashed ~02:33 local (2026-12-12): tracked tasks and all 10 background delegates were lost. Recovery audit found worktree-isolation failure: the WS1 (Q4_K) delegate wrote its harness fixes into the main tree (`scripts/verify_q4k.py`, patches to `shared/matmul.asm`/`shared/transformer.asm`/`01-qwen3-inference/test_q4k.asm`/`scripts/test_q4k.py`) instead of `worktree-ws1-q4k`. WS10 docs edits and the WS9 gate script survived correctly in their worktrees; WS2-WS8 left no files. Lessons: (1) pin the worktree path as the first line of every delegate brief and forbid main-tree writes; (2) audit `git status` in both trees at collection time; (3) `scripts/export_gguf.py` was untouched — the v3 exporter remains the WS1 gap. Dashboard lesson + priors recorded in `docs/cpu-inference/progress/estimates.jsonl`.

### 2026-12-12 — WS10 documentation consolidation (Wave 1)

WS10 docs pass (worktree `ws10-docs`, append-only here): `docs/cpu-inference/README.md`
index rows verified present for `llmasm-extension-plan.md`,
`handoff-2026-12-12.md`, and `requests-log.md` (`benchmarking-guide.md` row
pre-existed); `llmasm-extension-plan.md` execution-context note added.
Vocabulary verified: `q1/q2/q3/q4` denote **bit-widths, not Qwen generations**
(user correction recorded below at 2026-12-11), now stated explicitly at first
use in `choosing-cpu-models.md` §1. Handoff headline facts folded into
`README.md` Headline conclusions where absent. The 2026-12-12 program entry
above (~10 worktree subagents) already records the user instruction and is
**not duplicated** — this entry is the WS10-specific docs outcome only.

### 2026-12-12 — Wave 3 request: dashboard tabs, benchmarks, model coverage

User asked for: a dashboard tab listing supported models and their results;
benchmark upgrade; continued future waves; a stopwatch on agent runtimes that
excludes offline time; improved UI/UX, TypeScript-native with React + Mantine
if useful; mobile compatibility; dashboard work separated from llmasm engine
work; and a top-5 llmasm-vs-llama.cpp comparison tab. Follow-up correction:
"put the results in a file" — all dashboard data must live in JSON files under
`docs/cpu-inference/progress/`, never hardcoded in the app. Dispatched as
WS11–WS15 (see `future-waves-3.md`).

### 2026-12-12 — Wave 4 request: native support for all wanted models

User: "i want to improve the llmasm to support all the models i wanted natively."
Plan: `engine-extension-plan.md` (WS20-27): mixed-kind loader, LFM2 hybrid conv
blocks, Gemma3 SWA/norms, MiniCPM5, Qwen3.5, plus Q4_K INT8 speed kernel and
FAST_Q8 divergence bisect. Dispatched WS26 (mixed-kind design) + WS24
(MiniCPM5 investigation) immediately; implementation follows their designs.

### 2026-12-18 — Muse assignment + parallel engine work (≥10 subagents)

User: "continue working on the rest of the tasks, but give me an assignment.md to give to
muse which will not touch the same components" and "use at least 10 subagents".

Outcome: `assignment.md` added at repo root, pinning Muse to worktree
`~/.commandcode/worktrees/llm.asm/muse-nonengine` (branch `worktree-muse-nonengine`). Muse owns
only non-engine components: `dashboard/**`, `scripts/bench_suite.py`,
`mcp-servers/bench-analysis/**`, `scripts/export_weights.py`, `scripts/lora_merge_probe.py`,
new `scripts/test_lora_export.py` and `MUSE_REPORT.md`. Muse is forbidden from touching
`shared/**`, engine dirs, `Makefile`, `scripts/export_gguf.py`, `scripts/verify_ref.py`,
`docs/cpu-inference/**` and other coordinator-owned files. Coordinator side dispatched 11
subagents in isolated worktrees for engine/progress/docs workstreams (WS20, WS22, WS24, WS25,
WS26, WS27, WS28, WS29, WS30, WS31, WS32) — no shared component with Muse.

### 2026-12-18 — Parallel Wave 4 dispatch (12 worktrees, one per workstream)

User: "continue working on all features at once with subagents" and "use at least
10 subagents"; Muse assignment already committed (`assignment.md`).

Coordinator action: created/refreshed 12 isolated worktrees from `main`
(`398ec5d`) under `~/.commandcode/worktrees/llm.asm/` and dispatched one
subagent per workstream, each pinned to its absolute worktree and forbidden to
write the main tree or another worktree. No timed benchmark is running during
the dispatch; the host is shared by all agents, so all timings remain deferred
to a serial idle-gated pass after integration.

Workstreams dispatched: WS20 `ws20-lfm2` (LFM2 conv/attention + exporter),
WS22 `ws22-gemma3` (Gemma3 SWA/norms/GeGLU + Q8_0 export), WS24
`ws24-minicpm5` (probe + untied lm_head format/loader/exporter), WS25
`ws25-qwen35` (Qwen3.5 GGUF probe + design/first slice), WS26 `ws26-mixed`
(mixed Q4_K/Q6_K v3 loader/exporter/v3 oracle), WS27 `ws27-smollm2-q4k`
(general-K/native Q4_K_M for SmolLM2), WS28 `ws28-q4k` (Q4_K INT8 kernel +
unit harness), WS29 `ws29-fastq8` (FAST_Q8 divergence bisect/fix), WS30
`ws30-progress` (progress JSON audit/refresh + validator), WS31
`ws31-ws2-kquant` (Q5_K/Q2_K/Q3_K end-to-end), WS32 `ws32-docs-audit`
(docs/link/benchmark/support-claim audit), and Muse `muse-nonengine`
(non-engine assignment: dashboard, benchmark suite/MCP, LoRA export).
WS26/WS28 reused their existing worktrees after fast-forwarding to `main`;
the other ten were created fresh.

Merge/verification plan recorded in
`docs/cpu-inference/data/integration-plan-2026-12-18.md`: merge order
WS28 → WS26 → WS24 → WS27 → WS31 → WS29 → WS20 → WS22 → WS25 → Muse →
WS30 → WS32, resolving the shared `constants.inc` / `transformer.asm` /
`matmul.asm` / `threads.asm` / exporter / oracle conflicts manually, running
`make check` + `test-math` + feature oracle gates per merge, then one serial
idle-gated benchmark pass and a dashboard/docs refresh.

### 2026-12-20 — Sandbox defaults accepted; config-now build

User verbatim intent:
> "defaults accepted. build"

Decisions recorded from `docs/cpu-inference/subagent-sandbox-plan-2026-12-20.md` §10:
1. Research workers write a private workspace; the parent copies after review.
2. Keep `readBoundary: "system"` until telemetry and helper readonly paths work.
3. Sandbox allowlist is Hugging Face metadata/Hub hosts; S3 download names stay off default metadata work.
4. Windows GPU probing is helper-only after `scripts/windows-probe.sh`; raw PowerShell stays denied.
5. Workers may compile and run `04-gpu-probe` binaries inside the pinned workspace; no timed benches while agents share the host.
6. Only the user grants `download-weights` (`LLM_ASM_USER_DOWNLOAD_WEIGHTS=1`).

Build: `.cursor/sandbox.json`, fail-closed hooks, `scripts/host-telemetry.sh`, `scripts/windows-probe.sh`, local command ledger. Harness gaps remain: Task workspace field, named capabilities, sandboxed `/proc` telemetry, cheap sandbox setup.
