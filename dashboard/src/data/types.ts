// Types for the generated dashboard data module.
//
// The source of truth is the set of files under
// docs/cpu-inference/progress/ (synced into generated.json by
// scripts/sync-data.mjs). Every measured/optional numeric field is
// `number | null`: null means "not recorded in the logs" and must render
// as "n/r", never as 0 and never interpolated.

export type EstimateKind = 'estimate' | 'checkpoint' | 'actual' | 'lesson';

export interface EstimateRow {
  ts: string | null;
  ws: string | null;
  kind: EstimateKind | null;
  phase: string | null;
  phase_class: string | null;
  agent: string | null;
  started_at: string | null;
  elapsed_min: number | null;
  est_min_p50: number | null;
  est_min_p90: number | null;
  done_frac: number | null;
  blocker: string | null;
  note: string | null;
  actual_min: number | null;
  est_error: number | null;
  error_cause: string | null;
  /** e.g. actual wall-clock stopwatch string on some rows */
  actual?: string | null;
  [key: string]: unknown;
}

/** Bayesian predictive audit block, computed by sync from pooled actuals. */
export interface BayesInfo {
  factor: number;
  mu: number;
  var: number;
  n: number;
  class: string;
}

/** Per-workstream metadata emitted by sync (wave map + Python STATUS prose). */
export interface WsMeta {
  wave: string | null;
  title: string | null;
  status: string | null;
  bayes: BayesInfo | null;
  [key: string]: unknown;
}

export interface AgentLaunch {
  label: string | null;
  active_min: number | null;
  started_at?: string | null;
  ended_at?: string | null;
  [key: string]: unknown;
}

export interface AgentRun {
  ws: string;
  launches: AgentLaunch[];
  active_min: number | null;
  wall_min: number | null;
  offline_min: number | null;
  status: string | null;
  started_at?: string | null;
  [key: string]: unknown;
}

export interface AgentTokens {
  ws: string;
  agent_type: string | null;
  total_tokens: number | null;
  tool_uses: number | null;
  duration_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cache_read_tokens: number | null;
  cache_write_tokens: number | null;
  actual_usd: number | null;
  priced_equiv_usd: number | null;
  [key: string]: unknown;
}

export interface ModelResults {
  correctness: string | null;
  prefill_tps: number | null;
  decode_tps: number | null;
  measured: boolean | null;
  measured_at: string | null;
  loadavg: number | null;
  [key: string]: unknown;
}

export interface ModelEntry {
  id: string;
  family: string | null;
  params: string | null;
  arch: string | null;
  qk_norm: boolean | null;
  quant: string | null;
  artifact: string | null;
  bytes: number | null;
  status: string | null;
  results: ModelResults;
  notes: string | null;
  [key: string]: unknown;
}

export interface UnsupportedModel {
  id: string;
  why: string | null;
  evidence?: string | null;
  [key: string]: unknown;
}

export interface ModelHost {
  cpu?: string | null;
  ram_gib?: number | null;
  os?: string | null;
  [key: string]: unknown;
}

/** Free-form engine capability block (schemas vary per engine). */
export type EngineInfo = Record<string, unknown>;

export interface ModelsData {
  host: ModelHost | null;
  engines: Record<string, EngineInfo> | null;
  models: ModelEntry[];
  unsupported: UnsupportedModel[];
}

export interface BenchRun {
  model_id: string | null;
  engine: string | null;
  quant: string | null;
  prefill_tps: number | null;
  decode_tps: number | null;
  threads: number | null;
  model_bytes: number | null;
  rss_mb: number | null;
  measured_at: string | null;
  loadavg: number | null;
  confidence: string | null;
  loaded: boolean | null;
  [key: string]: unknown;
}

export interface BenchProtocol {
  warmup_runs?: number | null;
  measured_reps?: number | null;
  statistic?: string | null;
  gate?: string | null;
  prompt?: string | null;
  noise?: string | null;
  [key: string]: unknown;
}

export interface BenchData {
  protocol: BenchProtocol | null;
  runs: BenchRun[];
}

export interface Top5Model {
  rank: number | null;
  id: string;
  llmasm_artifact: string | null;
  llamacpp_gguf: string | null;
  /** true | "near ..." | "no ..." | null — see BenchmarksTab mismatch rule */
  quant_match: boolean | string | null;
  stats?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface Top5Data {
  criteria: string | null;
  models: Top5Model[];
  gaps: string[];
}

export interface GeneratedData {
  generatedAt: string | null;
  estimates: EstimateRow[];
  workstreams: Record<string, WsMeta>;
  agentRuns: { agents: AgentRun[]; method: string | null };
  tokens: { agents: AgentTokens[] };
  models: ModelsData;
  benchLlmasm: BenchData;
  benchLlamacpp: BenchData;
  top5: Top5Data;
}
