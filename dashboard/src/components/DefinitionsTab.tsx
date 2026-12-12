import type { ReactNode } from 'react';
import {
  Card,
  ScrollArea,
  Stack,
  Table,
  Text,
  Title,
} from '@mantine/core';

interface Definition {
  term: string;
  meaning: string;
}

/** Pedagogical glossary — definitions live here, not in the data files. */
const DEFINITIONS: Definition[] = [
  {
    term: 'Wave',
    meaning:
      'A dispatch round of workstreams, badged from the synced workstreams map (not row text): Wave 1 = disjoint first batch (kernel freeze WS1 + bench/docs/probes, no shared hot-file edits); Wave 2-prep→impl = prep ran in parallel, implementation unlocked after the WS1 v3 freeze; Wave 2-probe = decision deliverable ratified after the freeze; Wave 3 = WS11–WS14.',
  },
  {
    term: 'Phase class',
    meaning:
      'The kind of work a phase is, used to look up the Bayesian prior: kernel (engine code), bench (measurement harness), probe (read-only investigation), prep (design/read-only), docs (writing/indexing). Kernel work has the widest prior spread.',
  },
  {
    term: 'p50 / p90',
    meaning:
      'Forecast quantiles in minutes: p50 is the median expected remaining time, p90 the cautious upper bound (90% of runs finish inside it). Bayesian predictive: p90 = E × exp(μ_post + 1.28×sqrt(σ² + σ₀²/(n+1))), where E is p50 remaining, μ_post/σ² the pooled posterior (see below), σ₀ the class prior spread, and n the pooled actuals count — each card shows “Bayes ×factor (mu=…, var=…, n=…)” so the math is auditable, never a bare number. Priors: kernel (μ₀=0.35, σ₀=0.55), bench (0.20, 0.50), probe/docs/prep (0.15, 0.45); posterior μ_post = (n·m/σ² + μ₀/σ₀²)/(n/σ² + 1/σ₀²) from log-errors log(actual/p50) pooled within phase class, program-wide when a class has <2 actuals; σ² floored 0.04, capped 0.64. Raw latest-row p50/p90 are shown on cards only as secondary text.',
  },
  {
    term: 'done_frac',
    meaning:
      'The agent’s own estimate of fraction complete (0–1) at the moment the row was written. It is a progress signal, not a measurement — the bar on Overview, never used to fabricate times.',
  },
  {
    term: 'Run time / stopwatch',
    meaning:
      'Active time only: canonical agent-runs.json active_min (sum of delegate-reported durations per launch). estimates elapsed_min is legacy per-row only and never drives the stopwatch. Wall-clock spans include offline gaps (crashes, waiting on the coordinator) and are shown separately as “offline excluded”; when wall/offline were not recorded they render as n/r. The live ticker adds only now − started_at for running agents with a recorded start (labelled “active + live”); without started_at it is inert.',
  },
  {
    term: 'Tokens & prices',
    meaning:
      'total_tokens / tool_uses are official delegate-reported totals. The input/output/cache split is often not recorded, so those cells show n/r. “Actual $” is the real charge ($0.00 on the free tier); “priced-equiv $” is a reference valuation at paid list rates, never charged.',
  },
  {
    term: 'done',
    meaning:
      'A workstream is done only when an estimates row of kind "actual" carries a non-null actual_min — a measured finish, not an agent’s say-so (checkpoints with done_frac 1.0 alone do not count; lesson rows never un-done it). Done workstreams show 0 min remaining and 100% regardless of any later lesson row.',
  },
  {
    term: 'est_error / error_cause',
    meaning:
      'est_error = actual_min − p50 (signed minutes). error_cause labels why the forecast missed: accurate, infra (host/crash), host-contention, scope, unknown-mechanics, oracle-mismatch, missing-input.',
  },
  {
    term: 'n/r',
    meaning:
      '“Not recorded”: the value was never written to a log. The dashboard never invents, interpolates, or carries a 0 in place of a missing measurement.',
  },
  {
    term: 'quant mismatch',
    meaning:
      'A benchmark row where the llmasm artifact and the llama.cpp GGUF are not the same quantization (quant_match false / "no …"). Decode tok/s comparisons across different quants are flagged orange and should not be read as a pure engine comparison.',
  },
];

const WS_DEFINITIONS: Definition[] = [
  {
    term: 'WS1',
    meaning:
      'Finish + verify + report the Q4_K native kernel path (export, oracle checks, serial tok/s).',
  },
  {
    term: 'WS2',
    meaning: 'K-quant dequantizers/kernels for Q5_K, Q3_K, Q2_K (ggml-exact translation).',
  },
  {
    term: 'WS3',
    meaning: 'IQ-codebook (IQ2/IQ3) probe: fetch ggml sources, translate dequantizers, prove on synthetic data.',
  },
  {
    term: 'WS4',
    meaning:
      'No-Q/K-norm support: loader + exporter + reference changes so llama-arch models without q/k norms run.',
  },
  {
    term: 'WS5',
    meaning:
      'Header specials: carry chat-template special tokens (im_start/im_end/think) in the artifact header.',
  },
  {
    term: 'WS6',
    meaning: 'GGUF layout probe: decide packed-v3 vs direct GGUF loading from measured contiguity.',
  },
  {
    term: 'WS7',
    meaning: 'LoRA merge probe: adapter math, residency limits, and GGUF naming verification.',
  },
  {
    term: 'WS8',
    meaning: 'Benchmark harness fix: single-file budget allocator + load gate so one run fits its time budget.',
  },
  {
    term: 'WS9',
    meaning: 'Gate script audit + dated go/no-go report against the architecture note.',
  },
  {
    term: 'WS10',
    meaning: 'Docs finish: index rows, vocab pass, and keeping the program docs in sync.',
  },
  {
    term: 'WS11',
    meaning: 'Benchmark upgrade: the official profile (threads × reps, perplexity, smoke battery).',
  },
  {
    term: 'WS12',
    meaning: 'This dashboard: a standalone React/Mantine view over the JSON record files.',
  },
  {
    term: 'WS13',
    meaning: 'Model matrix: the supported/unsupported model inventory (models.json).',
  },
  {
    term: 'WS14',
    meaning: 'llama.cpp baseline: fetch/build the reference binary and produce comparable runs.',
  },
];

function DefinitionTable({
  title,
  rows,
}: {
  title: string;
  rows: Definition[];
}): ReactNode {
  return (
    <Stack gap="sm">
      <Title order={4}>{title}</Title>
      <ScrollArea>
        <Table striped withTableBorder miw={560}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th style={{ width: 180 }}>Term</Table.Th>
              <Table.Th>Meaning</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {rows.map((row) => (
              <Table.Tr key={row.term}>
                <Table.Td fw={600} tt="uppercase">
                  {row.term}
                </Table.Td>
                <Table.Td>{row.meaning}</Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </ScrollArea>
    </Stack>
  );
}

export function DefinitionsTab(): ReactNode {
  return (
    <Stack gap="lg">
      <Stack gap={4}>
        <Title order={3}>Definitions</Title>
        <Text size="sm" c="dimmed">
          How to read this dashboard. Every number shown comes from the JSON record files; the
          definitions below are the program’s shared vocabulary.
        </Text>
      </Stack>

      <Card withBorder padding="md" radius="md">
        <DefinitionTable title="Program terms" rows={DEFINITIONS} />
      </Card>

      <Card withBorder padding="md" radius="md">
        <DefinitionTable title="Workstreams (WS1–WS14)" rows={WS_DEFINITIONS} />
      </Card>

      <Text size="sm" c="dimmed">
        Protocol: <code>docs/cpu-inference/progress/dashboard-format.md</code> · Setbacks:{' '}
        <code>docs/cpu-inference/setbacks-log.md</code>. Numbers come from the synced JSON
        record files; workstream scope definitions above and the wave map are app constants
        (the wave map is emitted into generated data by sync, where noted).
      </Text>
    </Stack>
  );
}
