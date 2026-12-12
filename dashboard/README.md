# llm.asm dashboard

Standalone React + TypeScript + Mantine dashboard for the llm.asm agent program.
It renders workstream estimates, agent stopwatches, the model matrix, and
llmasm-vs-llama.cpp benchmarks from the JSON record files under
`docs/cpu-inference/progress/` — those files are the source of truth; nothing
is hardcoded in the app.

## Run

```bash
pnpm install
pnpm dev      # syncs data, then starts the Vite dev server
pnpm build    # syncs data, then writes dist/index.html (single self-contained file)
pnpm preview  # previews the built output
```

`pnpm sync` (scripts/sync-data.mjs) reads estimates.jsonl, agent-runs.json,
tokens.json, models.json, bench-llmasm.json, bench-llamacpp.json, and top5.json
and regenerates `src/data/generated.json`, the one module the app imports.
Missing sources degrade to empty data (rendered as "n/r"), never invented
values. The build output `dist/index.html` is fully self-contained thanks to
vite-plugin-singlefile — no server or runtime fetches needed.

No localStorage/sessionStorage/cookies are used, and there are no runtime
network fetches; all data arrives through the synced JSON module.
