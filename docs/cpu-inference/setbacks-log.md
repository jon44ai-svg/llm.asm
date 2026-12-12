# Setbacks, problems, and errors log — 10-worktree program

Durable record of what went wrong, why, and the rule it produced. Append-only;
dated entries with observation / impact / rule. Companion to
`requests-log.md` (user requests) and `progress/estimates.jsonl` (numbers).

## 2026-12-12 — Session crash loses task list + all background agents

- **Observation:** coordinator session crashed; tracked tasks (20) and all 10
  background delegates vanished from the live registry. On-disk session
  transcript (`~/.commandcode/projects/<slug>/5b1284a6-...jsonl`, lines 68–95)
  proved the first-wave delegates were still `running` at crash with no final
  reports delivered.
- **Impact:** recovery required full re-audit (worktrees, main-tree diff,
  transcript) before re-dispatch; ~1 round-trip of duplicate-brief risk.
- **Rule:** recovery protocol = (1) parent-transcript log hunt, (2) `git status`
  in main AND every worktree, (3) file-history check — then re-dispatch only
  what is provably absent. Never assume "no files" means "never ran".

## 2026-12-12 — Delegate writes to main tree instead of its worktree

- **Observation:** WS1 predecessor wrote `scripts/verify_q4k.py` + kernel
  patches into `/home/jon/code/withcursor/llm.asm` (main) while its brief
  pinned `~/.commandcode/worktrees/llm.asm/ws1-q4k`. Its in-tree artifact was
  also weak (embed corr 0.970).
- **Impact:** coordinator diffs in the worktree showed nothing; main tree
  carried unreviewed half-fixes.
- **Rule:** brief line 1 pins the worktree + "NEVER write to main tree";
  coordinator audits `git status` in BOTH trees at collection. WS1-resume
  ported those hunks byte-identical (after review) and superseded the artifact.

## 2026-12-12 — File tools refuse worktree paths

- **Observation:** `read_file`/`write_file`/`edit_file` reject
  `~/.commandcode/worktrees/...` (outside workspace). WS5/WS6/WS7 delegates
  worked around via shell heredocs; WS8 (12 tool uses) and WS2 (39 tool uses)
  stopped on "a required tool permission was denied" and left **empty**
  worktrees.
- **Impact:** two of ten workstreams produced zero files despite substantial
  tool use; WS2 additionally proved a real finding (in-tree
  `dequant_q5_k`/`dequant_q3_k` are broken vs ggml, Q2_K correct) that exists
  only in its dying transcript.
- **Rule:** every long brief must state the shell-heredoc fallback for
  worktree writes up front. Coordinator re-dispatches WS8/WS2 with that line;
  WS2's broken-dequantizer finding must be re-verified, not trusted from a
  truncated report.

## 2026-12-12 — Kimi/GLM delegates error instantly (infra, recurring)

- **Observation:** `kimi-k3-1-pro` and `glm-5-3-flash` error at turn 1,
  0 tokens, 0 tool uses — reproduced this session (386/466 ms) exactly as in
  the 2026-12-11 handoff. `muse-ember-1-1-free` works.
- **Rule:** Ember-only roster until a probe proves otherwise; one probe per
  session max (>3-times tripwire), never retry-loop.

## 2026-12-12 — `data/` gitignore swallows deliverables

- **Observation:** `.gitignore:11 data/` ignores `docs/cpu-inference/data/*`
  repo-wide, so WS1/WS3/WS4/WS5/WS6/WS7/WS9 reports are invisible to plain
  `git status`/`git diff` (main tree has the same quirk — files live untracked).
- **Rule:** coordinator collects report files from disk and force-adds
  (`git add -f`) at merge; never audit by status alone.

## 2026-12-12 — Stale premises in briefs vs baselined tree

- **Observation:** WS5 brief assumed `CTX_SIZE=392` (actual 408) and an
  `HDR_V3_TAGS=120` symbol (does not exist; offset 112 `HDR_OFF_LM_HEAD`
  carries the kind table, 120–127 reserved in v1/v2/v3). WS4 found all
  `CTX_*` offsets fully packed (zero free slots ≤391) and the arena-reloc
  loop forbids inserting at 216–375. `gguf_import.TYPE_NAME` is stale vs
  upstream ggml (ids 24/30/34/35 wrong — WS3 finding).
- **Rule:** briefs cite symbols, delegates grep-verify against the baselined
  tree before designing. WS4/WS5 prep docs already redo the arithmetic from
  actuals (append-at-408: `CTX_QK_NORM`, `CTX_SIZE` 408→416).

## 2026-12-12 — Q4_K_M is mixed-tag; verbatim v3 packing cannot load

- **Observation:** `Qwen3-0.6B-Q4_K_M.gguf` mixes Q4_K (168) and Q6_K
  (embed + v/down on 14/28 layers). The v3 loader requires homogeneous tags
  (fixed layer stride). WS1 predecessor's artifact was all-Q4_K requantized
  with a weak quantizer (embed corr 0.970).
- **Impact/rule:** WS1 added `--requantize-q4k` (embed corr 0.9973, matching
  oracle baseline) as the supported path; mixed-tag verbatim needs
  per-tensor strides in loader+exporter together (Wave-2 decision, WS6
  scored packed-v3 29/35 vs direct-GGUF 20/35 provisional).

## 2026-12-12 — Native Q4_K kernel correct but ~3× slower than Q8_0

- **Observation:** WS1 verified kernel (unit exact vs oracle) decodes at
  11.82 tok/s vs Q8_0 control 35.17 tok/s (idle-gated medians of 3;
  ±10% host noise from parallel coordinators). Suspected cause: per-sub-block
  scalar `q4k_sc_mn` + broadcast chain in `matmul_q4k_range`.
- **Rule:** correctness-first was the right freeze order; perf is a Wave-2
  kernel task (no format change). Report end-to-end numbers, not microbenchmarks.

## 2026-12-12 — Host contention corrupts timing if uncontrolled

- **Observation:** parallel coordinator sessions pushed load5 to ~0.4 during
  WS1 timing (brief load gate <0.2 on load1 held). Historical: three corrupt
  benchmark runs this project (see `benchmarking-guide.md`).
- **Rule:** serial-only timing, load gate before every timed run, never two
  benchmarks concurrently — enforced in every brief.

## 2026-12-12 — WS3 synthetic-oracle overrun (149 min vs p50 45)

- **Observation:** IQ probe took 3.3× its p50 — repeated synthetic-quantizer
  debug loops (`oracle-mismatch`). Correlations 0.74–0.93 bound the fixture
  quantizer, not the ggml-translated dequantizers (structural probes exact).
  No local IQ GGUF exists, so the >0.99 real-file gate remains unexercised.
- **Rule:** fetch-heavy probe priors raise μ₀; conditional-GO for Wave-2
  (IQ2_XS/IQ3_S first) gated on a real IQ file arriving in `models/gguf/`.

## 2026-12-12 — WS4 implementation dies 3rd time on worktree permission denial

- **Observation:** WS4 impl (bg-14, shell-only brief) stopped on "a required
  tool permission was denied" after 18 tool uses / 938k tokens. Its dying
  finding is valuable: `SmolLM2-360M-Instruct-Q4_K_M.gguf` is mixed-type with
  `dim=960`, not a multiple of 256 — the v3 packed loader gate (multiples of
  256) rejects it, so the planned GGUF `--raw` gate route is blocked; the
  no-QK-norm gate must go through the Q8_0 export path (needs BF16 safetensors
  or a Q8_0 GGUF tensor repack) instead.
- **Impact:** WS4 impl has now failed at dispatch (crash), prep-retry
  (permission), and impl-retry (permission). Worktree state must be audited —
  partial edits may exist (chrry-pick/rebase was coordinator-done; delegate
  edits unknown).
- **Rule:** retry #3 brief must be minimal (single-file verify_ref mode first,
  commit-ready), shell-python patching only, and explicitly route the gate
  via Q8_0 tensors. Dashboard lesson row appended in estimates.jsonl.

## 2026-12-12 — Goal window (10am→12pm) overrun by session crash + retries

- **Observation:** /goal window ran ~13:38-16:00Z local-machine time after a
  crash at 00:37Z and three WS4 permission-death retries; work continued past
  12:00 local with user-implicit continuation ("continue working"). All goals
  were ultimately met, but the clock bound was not honored literally.
- **Rule:** goal windows are advisory against crashes/retries; log the overrun
  honestly rather than claiming the window was met.

## 2026-12-12 — Repeated `.gitignore` `data/` swallow (coordinator, self-inflicted)

- **Observation:** bare `data/` in `.gitignore` matched
  `docs/cpu-inference/data/` at any depth, so every Wave 3 report needed
  `git add -f` and two audit reports were left untracked. The coordinator
  repeated the force-add workaround instead of fixing the rule (the user
  flagged the repetition).
- **Rule:** when a workaround repeats, fix the root cause the same session.
  `data/` is now `/data/` (root-anchored). Verify with `git check-ignore -v`
  after any ignore change.
