// Sync dashboard data from the program's JSON record files.
//
// Reads (relative to this repo):
//   docs/cpu-inference/progress/estimates.jsonl
//   docs/cpu-inference/progress/agent-runs.json
//   docs/cpu-inference/progress/tokens.json
//   docs/cpu-inference/progress/models.json
//   docs/cpu-inference/progress/bench-llmasm.json
//   docs/cpu-inference/progress/bench-llamacpp.json
//   docs/cpu-inference/progress/top5.json
//
// Writes src/data/generated.json, the single module the app imports.
// Missing/unreadable sources degrade to empty arrays/objects (rendered as
// "n/r" by the UI) and are reported as MISSING. Node builtins only.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = dirname(fileURLToPath(import.meta.url));
const dashboardDir = join(scriptDir, '..');
const progressDir = join(dashboardDir, '..', 'docs', 'cpu-inference', 'progress');
const outFile = join(dashboardDir, 'src', 'data', 'generated.json');

function readJsonFile(name, fallback) {
  const path = join(progressDir, name);
  if (!existsSync(path)) {
    console.log(`${name}: MISSING (using empty fallback)`);
    return fallback;
  }
  try {
    const parsed = JSON.parse(readFileSync(path, 'utf8'));
    return parsed;
  } catch (err) {
    console.log(`${name}: MISSING (unparseable, ${err.message}; using empty fallback)`);
    return fallback;
  }
}

function readEstimates() {
  const name = 'estimates.jsonl';
  const path = join(progressDir, name);
  if (!existsSync(path)) {
    console.log(`${name}: MISSING (using empty fallback)`);
    return [];
  }
  const rows = [];
  let skipped = 0;
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      rows.push(JSON.parse(trimmed));
    } catch {
      skipped += 1;
    }
  }
  console.log(
    `${name}: ${rows.length} rows read${skipped > 0 ? ` (${skipped} unparseable lines skipped)` : ''}`,
  );
  return rows;
}

function asAgents(raw) {
  return raw && Array.isArray(raw.agents) ? raw.agents : [];
}

function asBench(raw) {
  return {
    protocol: raw && typeof raw === 'object' ? (raw.protocol ?? null) : null,
    runs: raw && Array.isArray(raw.runs) ? raw.runs : [],
  };
}

const estimates = readEstimates();

const agentRunsRaw = readJsonFile('agent-runs.json', { agents: [] });
console.log(`agent-runs.json: ${asAgents(agentRunsRaw).length} agents read`);

const tokensRaw = readJsonFile('tokens.json', { agents: [] });
console.log(`tokens.json: ${asAgents(tokensRaw).length} agents read`);

const modelsRaw = readJsonFile('models.json', { models: [], unsupported: [], engines: {} });
const models = {
  host: modelsRaw && typeof modelsRaw === 'object' ? (modelsRaw.host ?? null) : null,
  engines:
    modelsRaw && typeof modelsRaw === 'object' && modelsRaw.engines && typeof modelsRaw.engines === 'object'
      ? modelsRaw.engines
      : {},
  models: modelsRaw && Array.isArray(modelsRaw.models) ? modelsRaw.models : [],
  unsupported:
    modelsRaw && Array.isArray(modelsRaw.unsupported) ? modelsRaw.unsupported : [],
};
console.log(
  `models.json: ${models.models.length} models, ${models.unsupported.length} unsupported read`,
);

const benchLlmasmRaw = readJsonFile('bench-llmasm.json', { runs: [] });
const benchLlmasm = asBench(benchLlmasmRaw);
console.log(`bench-llmasm.json: ${benchLlmasm.runs.length} runs read`);

const benchLlamacppRaw = readJsonFile('bench-llamacpp.json', { runs: [] });
const benchLlamacpp = asBench(benchLlamacppRaw);
console.log(`bench-llamacpp.json: ${benchLlamacpp.runs.length} runs read`);

const top5Raw = readJsonFile('top5.json', { models: [], gaps: [] });
const top5 = {
  criteria: top5Raw && typeof top5Raw === 'object' ? (top5Raw.criteria ?? null) : null,
  models: top5Raw && Array.isArray(top5Raw.models) ? top5Raw.models : [],
  gaps: top5Raw && Array.isArray(top5Raw.gaps) ? top5Raw.gaps : [],
};
console.log(`top5.json: ${top5.models.length} models read`);

const generated = {
  generatedAt: new Date().toISOString(),
  estimates,
  agentRuns: {
    agents: asAgents(agentRunsRaw),
    method:
      agentRunsRaw && typeof agentRunsRaw === 'object' ? (agentRunsRaw.method ?? null) : null,
  },
  tokens: { agents: asAgents(tokensRaw) },
  models,
  benchLlmasm,
  benchLlamacpp,
  top5,
};

mkdirSync(dirname(outFile), { recursive: true });
writeFileSync(outFile, `${JSON.stringify(generated, null, 2)}\n`, 'utf8');
console.log(`generated.json written (${estimates.length} estimates, generatedAt ${generated.generatedAt})`);
