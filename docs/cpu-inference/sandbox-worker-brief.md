# Sandbox worker brief

Use this brief for every parent, Task, and worktree session on llm.asm.

## Steps

1. Pin the workspace before the first Shell.
   - Coordinator: `/home/jon/code/withcursor/llm.asm` for dispatch and review only.
   - Worktree: `/home/jon/.grok/worktrees/llm.asm/<name>`.
   - Research: a private research workspace. Coordinator `research/` writes happen only when the user assigned that.
   - Completion: the session workspace equals the assigned tree. If it does not, stop.

2. Stay sandboxed. Never recover with `required_permissions: ["all"]`.
   - Completion: every sandbox miss is recorded and mapped to `workspace`, `network-hf`, `host-telemetry`, `windows-probe`, `device-gpu`, or `download-weights`.

3. Collect host facts with helpers.
   - `scripts/host-telemetry.sh`
   - `scripts/windows-probe.sh c-free|toolchain|test-path|vulkaninfo-summary|nasm-version`
   - Completion: RAM, load, `nproc`, WSL `df`, real `C:` free space, and `/dev/dri` `/dev/dxg` errno are recorded. WSL `df /` is not the download budget.

4. Keep writes inside the pinned workspace. Copy transcripts into workspace `tmp/` before audit. Do not read `/home/jon/.grok/agent-host-daemon/...`.
   - Completion: `git status` in other trees is unchanged by this worker.

5. Downloads.
   - Metadata may be fetched when the task asks for research.
   - Treat large metadata such as Gemma 4 `tokenizer.json` as a quota event.
   - Weights, GGUF, and unofficial quants need a user `download-weights` grant (`LLM_ASM_USER_DOWNLOAD_WEIGHTS=1`), a size check against real `C:` free space, and a destination in the assigned workspace or `models/`.
   - Completion: no weight download ran without that grant.

6. GPU work.
   - Compile and run `04-gpu-probe` binaries inside the pinned workspace.
   - No timed benchmarks while agents share this host.
   - Windows GPU probing goes through `scripts/windows-probe.sh` only.
   - Completion: no raw `powershell.exe`, no recursive Windows disk walk.

## Accepted defaults (2026-12-20)

1. Research workers write a private workspace; the parent copies after review.
2. Keep `readBoundary: "system"` until telemetry and helper readonly paths work.
3. Sandbox network allowlist is Hugging Face metadata/Hub hosts; S3 download names stay off until a user `download-weights` grant.
4. Windows GPU probing is helper-only. Raw PowerShell stays denied.
5. Workspace compile/run of `04-gpu-probe` is allowed.
6. Only the user grants `download-weights`.

Full policy: [`subagent-sandbox-plan-2026-12-20.md`](subagent-sandbox-plan-2026-12-20.md).
