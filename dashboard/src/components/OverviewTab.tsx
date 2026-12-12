import type { ReactNode } from 'react';
import { Card, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import type { AgentTokens, EstimateRow, WsMeta } from '../data/types';
import { fmtCompact, fmtInt, fmtMinutes, fmtUsd } from '../lib/format';
import { Nr, Stat, WsCard } from './Shared';
import type { WsSummary } from './Shared';

function finiteOrNull(value: number | null): number | null {
  return value != null && Number.isFinite(value) ? value : null;
}

/** Latest non-lesson row carrying estimate fields; falls back to the file-last row. */
function latestEstimateRow(rows: EstimateRow[]): EstimateRow {
  for (let i = rows.length - 1; i >= 0; i -= 1) {
    const row = rows[i];
    if (row.kind === 'lesson') continue;
    if (finiteOrNull(row.est_min_p50) != null || finiteOrNull(row.est_min_p90) != null) {
      return row;
    }
    if (row.kind === 'actual' || row.kind === 'checkpoint' || row.kind === 'estimate') {
      return row;
    }
  }
  return rows[rows.length - 1] ?? rows[0];
}

export function OverviewTab({
  estimates,
  workstreams,
  tokens,
}: {
  estimates: EstimateRow[];
  workstreams: Record<string, WsMeta>;
  tokens: AgentTokens[];
}): ReactNode {
  const byWs = new Map<string, EstimateRow[]>();
  for (const row of estimates) {
    if (!row.ws || row.ws === 'program') continue;
    const list = byWs.get(row.ws) ?? [];
    list.push(row);
    byWs.set(row.ws, list);
  }

  const summaries: WsSummary[] = [...byWs.entries()]
    .map(([ws, rows]): WsSummary => {
      const latest = latestEstimateRow(rows);
      const lastRow = rows[rows.length - 1] ?? rows[0];
      const isDone = rows.some((r) => r.kind === 'actual' && r.actual_min != null);
      const meta = workstreams[ws] ?? null;
      const elapsedMax = rows.reduce(
        (max, r) => Math.max(max, finiteOrNull(r.elapsed_min) ?? 0),
        0,
      );
      const rawP50 = finiteOrNull(latest.est_min_p50);
      const rawP90 = finiteOrNull(latest.est_min_p90);
      const remainP50 = isDone ? 0 : rawP50 != null ? Math.max(0, rawP50 - elapsedMax) : null;
      const p90Remaining: number | null = isDone
        ? 0
        : meta?.bayes
          ? remainP50 != null
            ? remainP50 * meta.bayes.factor
            : null
          : rawP90 != null && remainP50 != null
            ? Math.max(0, rawP90 - elapsedMax)
            : null;
      return { ws, rows, latest, lastRow, isDone, p90Remaining, meta };
    })
    .sort((a, b) => a.ws.localeCompare(b.ws));

  const doneCount = summaries.filter((s) => s.isDone).length;
  const runningCount = summaries.length - doneCount;
  const p90Sum = summaries.reduce((sum, s) => sum + (s.p90Remaining ?? 0), 0);
  const hasAnyP90 = summaries.some((s) => s.p90Remaining != null);

  const totalTokens = tokens.reduce((sum, t) => sum + (t.total_tokens ?? 0), 0);
  const totalToolUses = tokens.reduce((sum, t) => sum + (t.tool_uses ?? 0), 0);
  const actualUsd = tokens.reduce((sum, t) => sum + (t.actual_usd ?? 0), 0);
  const pricedUsd = tokens.reduce((sum, t) => sum + (t.priced_equiv_usd ?? 0), 0);
  const hasTokens = tokens.length > 0;

  return (
    <Stack gap="lg">
      <Card withBorder padding="md" radius="md">
        <Stack gap="sm">
          <Title order={3}>Program summary</Title>
          <SimpleGrid cols={{ base: 2, xs: 3, md: 6 }} spacing="md">
            <Stat label="workstreams done">
              {summaries.length > 0 ? `${doneCount}/${summaries.length}` : <Nr />}
            </Stat>
            <Stat label="running">
              {summaries.length > 0 ? String(runningCount) : <Nr />}
            </Stat>
            <Stat label="sum p90 remaining" hint="Bayes predictive; done = 0">
              {hasAnyP90 ? fmtMinutes(p90Sum) ?? <Nr /> : <Nr />}
            </Stat>
            <Stat label="total tokens">
              {hasTokens ? fmtCompact(totalTokens) ?? <Nr /> : <Nr />}
            </Stat>
            <Stat label="tool uses">
              {hasTokens ? fmtInt(totalToolUses) ?? <Nr /> : <Nr />}
            </Stat>
            <Stat label="actual spend (USD)">
              {hasTokens ? fmtUsd(actualUsd) ?? <Nr /> : <Nr />}
            </Stat>
          </SimpleGrid>
          <Text size="sm" c="dimmed">
            Priced-equivalent reference (paid list rates, not a charge):{' '}
            {hasTokens ? fmtUsd(pricedUsd) ?? <Nr /> : <Nr />} · “done” = an{' '}
            <code>actual</code> row with a recorded <code>actual_min</code>. Totals come only
            from recorded token rows — missing splits stay <Nr />.
          </Text>
        </Stack>
      </Card>

      {summaries.length === 0 ? (
        <Text c="dimmed">
          No workstream estimates recorded yet <Nr /> — run <code>pnpm sync</code> to import{' '}
          <code>estimates.jsonl</code>.
        </Text>
      ) : (
        <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }} spacing="md">
          {summaries.map((summary) => (
            <WsCard key={summary.ws} summary={summary} />
          ))}
        </SimpleGrid>
      )}
    </Stack>
  );
}
