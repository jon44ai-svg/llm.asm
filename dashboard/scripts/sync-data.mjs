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

// --- Bayesian predictive p90 + workstream metadata ---------------------------
// Port of scripts/render_dashboard.py (PRIORS/posterior, ORDER, STATUS, WAVE),
// per docs/cpu-inference/progress/dashboard-format.md: pooled log-error
// posterior per phase_class (program-wide fallback if a class has <2 actuals),
// predictive factor exp(mu + 1.28*sqrt(var + s0^2/(n+1))). Logged errors are
// log(actual_min / est_min_p50) over rows with both fields recorded and
// positive; a class with no pool of >=2 uses all program actuals; no actuals
// at all => prior-only (n=0).
const PRIORS = {
  kernel: [0.35, 0.55],
  bench: [0.2, 0.5],
  probe: [0.15, 0.45],
  docs: [0.15, 0.45],
  prep: [0.15, 0.45],
};

const WAVE = {
  ws1: '1',
  ws3: '1',
  ws7: '1',
  ws8: '1',
  ws9: '1',
  ws10: '1',
  ws2: '2-prep→impl',
  ws4: '2-prep→impl',
  ws5: '2-prep→impl',
  ws6: '2-probe',
  ws11: '3',
  ws12: '3',
  ws13: '3',
  ws14: '3',
};

// Python STATUS prose (title, status), carried verbatim where available.
const STATUS = {
  ws1: ['Q4_K finish+verify', 'MERGED 40b74a8 · v3 frozen'],
  ws8: ['Bench MCP budget fix', 'MERGED ad7eab2 · budget proven 114.6s/120s (contention t2 TIMEOUT)'],
  ws3: ['IQ/TQ prototype', 'collected · conditional GO (synthetic only)'],
  ws7: ['LoRA merge prototype', 'collected · merge-at-export wins'],
  ws9: ['Qwen3.8/Qwen4 gate', 'collected · NO-GO verdict'],
  ws10: ['Docs consolidation', 'MERGED 422208b'],
  ws2: ['K-quants impl', 'MERGED 90003c8 · unit-proven vs ggml-exact oracle; tok/s unmeasured (host busy)'],
  ws4: ['No-QK-norm impl', 'MERGED 580242f+ee378d5 · SmolLM2 real-weights gate PASS'],
  ws5: ['Specials/EOS impl', 'MERGED 8afcf8c · Qwen3 byte-identity gate PASS'],
  ws6: ['GGUF loader probe', 'collected · packed-v3 29/35 provisional'],
};

function posterior(clsName, actuals) {
  let pool = actuals.filter((r) => r.phase_class === clsName);
  if (pool.length < 2) pool = actuals;
  const prior = PRIORS[clsName] ?? [0.15, 0.45];
  const mu0 = prior[0];
  const s0 = prior[1];
  if (pool.length === 0) return { mu: mu0, var: s0 * s0, n: 0, s0 };
  const errs = pool.map((r) => Math.log(r.actual_min / r.est_min_p50));
  const n = errs.length;
  const m = errs.reduce((s, e) => s + e, 0) / n;
  let variance = n > 1 ? errs.reduce((s, e) => s + (e - m) * (e - m), 0) / n : 0.16;
  variance = Math.max(0.04, Math.min(0.64, variance));
  const mu = (n * m / variance + mu0 / (s0 * s0)) / (n / variance + 1 / (s0 * s0));
  return { mu, var: variance, n, s0 };
}

function computeWorkstreams(rows) {
  const actuals = rows.filter(
    (r) =>
      r &&
      r.kind === 'actual' &&
      typeof r.actual_min === 'number' &&
      r.actual_min > 0 &&
      typeof r.est_min_p50 === 'number' &&
      r.est_min_p50 > 0,
  );
  const byWs = new Map();
  for (const row of rows) {
    if (!row || !row.ws || row.ws === 'program') continue;
    const list = byWs.get(row.ws) ?? [];
    list.push(row);
    byWs.set(row.ws, list);
  }
  const workstreams = {};
  for (const [ws, wsRows] of byWs.entries()) {
    // Phase class = latest row that carries one (mirrors Python's latest-row
    // class, but lesson rows without a class no longer poison it).
    let clsName = 'docs';
    for (let i = wsRows.length - 1; i >= 0; i -= 1) {
      if (wsRows[i].phase_class) {
        clsName = wsRows[i].phase_class;
        break;
      }
    }
    const { mu, var: variance, n, s0 } = posterior(clsName, actuals);
    const factor = Math.exp(mu + 1.28 * Math.sqrt(variance + (s0 * s0) / (n + 1)));
    const status = STATUS[ws] ?? [null, null];
    workstreams[ws] = {
      wave: WAVE[ws] ?? null,
      title: status[0],
      status: status[1],
      bayes: { factor, mu, var: variance, n, class: clsName },
    };
  }
  // Wave/title-only entries for workstreams without estimate rows yet.
  for (const ws of Object.keys(WAVE)) {
    if (!workstreams[ws]) {
      const status = STATUS[ws] ?? [null, null];
      workstreams[ws] = { wave: WAVE[ws], title: status[0], status: status[1], bayes: null };
    }
  }
  return workstreams;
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
  workstreams: computeWorkstreams(estimates),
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
