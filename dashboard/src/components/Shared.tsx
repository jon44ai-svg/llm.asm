import type { ReactNode } from 'react';
import { Badge, Box, Card, Group, Progress, Stack, Text, Tooltip } from '@mantine/core';
import type { AgentTokens, EstimateRow, WsMeta } from '../data/types';
import { fmtCompact, fmtMinutes, fmtTimestamp } from '../lib/format';

/** "n/r" (not recorded) marker — used everywhere a value is missing. */
export function Nr({ label }: { label?: string }): ReactNode {
  return (
    <Tooltip label={label ?? 'not recorded in logs'} withArrow>
      <Text span size="sm" c="dimmed" fs="italic">
        n/r
      </Text>
    </Tooltip>
  );
}

export function Stat({
  label,
  children,
  hint,
}: {
  label: string;
  children: ReactNode;
  hint?: string | null;
}): ReactNode {
  return (
    <Box>
      <Text size="xl" fw={700} lh={1.1}>
        {children}
      </Text>
      <Text size="xs" c="dimmed" tt="uppercase" mt={2}>
        {label}
      </Text>
      {hint ? (
        <Text size="xs" c="dimmed">
          {hint}
        </Text>
      ) : null}
    </Box>
  );
}

/**
 * Token split composition (input/output/cache). Null segments render as an
 * explicit "n/r" segment (grey, full row height), never as zero-width silence:
 * an unrecorded split must not read as a measured 0.
 */
export function TokenBar({ tokens }: { tokens: AgentTokens | undefined }): ReactNode {
  if (!tokens) return null;
  const input = tokens.input_tokens ?? null;
  const output = tokens.output_tokens ?? null;
  const cacheKnown =
    tokens.cache_read_tokens != null || tokens.cache_write_tokens != null
      ? (tokens.cache_read_tokens ?? 0) + (tokens.cache_write_tokens ?? 0)
      : null;
  const knownTotal = (input ?? 0) + (output ?? 0) + (cacheKnown ?? 0);

  const seg = (value: number | null, color: string, key: string): ReactNode => (
    <Box
      key={key}
      style={{
        flex: value != null && knownTotal > 0 ? `${value} 1 0%` : '1 1 0%',
        height: '100%',
        background:
          value != null
            ? `var(--mantine-color-${color}-6)`
            : 'var(--mantine-color-default-border)',
      }}
    />
  );

  return (
    <Stack gap={4}>
      <Box style={{ display: 'flex', height: 8, borderRadius: 4, overflow: 'hidden' }}>
        {seg(input, 'blue', 'in')}
        {seg(output, 'teal', 'out')}
        {seg(cacheKnown, 'grape', 'cache')}
      </Box>
      <Group gap="md" wrap="wrap">
        <LegendDot
          color="blue"
          label={`in ${fmtCompact(tokens.input_tokens) ?? 'n/r'}`}
        />
        <LegendDot
          color="teal"
          label={`out ${fmtCompact(tokens.output_tokens) ?? 'n/r'}`}
        />
        <LegendDot
          color="grape"
          label={`cache ${fmtCompact(cacheKnown) ?? 'n/r'}`}
        />
      </Group>
    </Stack>
  );
}

function LegendDot({ color, label }: { color: string; label: string }): ReactNode {
  return (
    <Group gap={6} wrap="nowrap">
      <Box
        style={{
          width: 8,
          height: 8,
          borderRadius: 2,
          background: `var(--mantine-color-${color}-6)`,
        }}
      />
      <Text size="xs" c="dimmed">
        {label}
      </Text>
    </Group>
  );
}

/** Horizontal comparison bar for one decode tok/s value, scaled to the row max. */
export function DecodeBar({
  value,
  max,
  color,
  label,
}: {
  value: number | null;
  max: number | null;
  color: string;
  label: string;
}): ReactNode {
  const pct =
    value != null && max != null && max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return (
    <Group gap="xs" wrap="nowrap" align="center">
      <Badge size="xs" variant="light" color={color} style={{ minWidth: 74 }}>
        {label}
      </Badge>
      <Progress value={pct} color={color} size="sm" style={{ flex: 1, minWidth: 0 }} />
      <Text size="xs" c="dimmed" miw={52} ta="right" ff="monospace">
        {value != null ? `${value.toFixed(1)}` : 'n/r'}
      </Text>
    </Group>
  );
}

export interface WsSummary {
  ws: string;
  rows: EstimateRow[];
  /** Latest NON-lesson row carrying estimate fields (fallback: latest row). */
  latest: EstimateRow;
  /** Latest row overall, for metadata (title/blocker/note/timestamps). */
  lastRow: EstimateRow;
  isDone: boolean;
  /** Bayes-predictive remaining p90 in minutes; 0 when done, null when unknowable. */
  p90Remaining: number | null;
  meta: WsMeta | null;
}

function finiteOrNull(value: number | null): number | null {
  return value != null && Number.isFinite(value) ? value : null;
}

/** One workstream card. Remaining times follow the Python semantics: done
 *  workstreams show 0 remaining (never a lesson row's raw estimates), and the
 *  headline p90 is the Bayesian predictive value when sync emitted one. */
export function WsCard({ summary }: { summary: WsSummary }): ReactNode {
  const { ws, latest, lastRow, isDone, p90Remaining, meta } = summary;
  const elapsedMax = summary.rows.reduce(
    (max, r) => Math.max(max, finiteOrNull(r.elapsed_min) ?? 0),
    0,
  );

  const doneFrac = finiteOrNull(latest.done_frac);
  const pct: number | null = isDone
    ? 100
    : doneFrac != null
      ? Math.max(0, Math.min(100, doneFrac * 100))
      : null;

  const rawP50 = finiteOrNull(latest.est_min_p50);
  const rawP90 = finiteOrNull(latest.est_min_p90);
  const p50Remaining: number | null = isDone
    ? 0
    : rawP50 != null
      ? Math.max(0, rawP50 - elapsedMax)
      : null;
  const bayes = meta?.bayes ?? null;

  const title = meta?.title ?? lastRow.phase ?? 'phase n/r';
  const subline = [
    meta?.status ?? null,
    latest.phase_class ?? lastRow.phase_class ?? null,
  ]
    .filter((part): part is string => part != null && part !== '')
    .join(' · ');

  return (
    <Card withBorder padding="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" align="flex-start" wrap="wrap">
          <Stack gap={2}>
            <Group gap="xs" wrap="wrap">
              <Text fw={700} tt="uppercase">
                {ws} · {title}
              </Text>
              {meta?.wave ? (
                <Badge size="sm" variant="light" color="grape">
                  Wave {meta.wave}
                </Badge>
              ) : null}
              {isDone ? (
                <Badge size="sm" color="teal">
                  done
                </Badge>
              ) : (
                <Badge size="sm" variant="light" color="blue">
                  in progress
                </Badge>
              )}
            </Group>
            {subline ? (
              <Text size="sm" c="dimmed">
                {subline}
              </Text>
            ) : null}
          </Stack>
        </Group>

        {pct == null ? (
          <Text size="sm" c="dimmed">
            progress <Nr />
          </Text>
        ) : (
          <Stack gap={4}>
            <div
              role="progressbar"
              aria-valuenow={Math.round(pct)}
              aria-valuemin={0}
              aria-valuemax={100}
              style={{
                height: 8,
                borderRadius: 4,
                background: 'var(--mantine-color-default-border)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${pct}%`,
                  height: '100%',
                  background: isDone
                    ? 'var(--mantine-color-teal-6)'
                    : 'var(--mantine-color-blue-6)',
                }}
              />
            </div>
            <Text size="xs" c="dimmed">
              {Math.round(pct)}% done
            </Text>
          </Stack>
        )}

        <Group gap="lg" wrap="wrap">
          <Stat label="p50 remaining">
            {p50Remaining != null ? (fmtMinutes(p50Remaining) ?? '0.0m') : <Nr />}
          </Stat>
          <Stat label="p90 remaining (Bayes)">
            {p90Remaining != null ? (fmtMinutes(p90Remaining) ?? '0.0m') : <Nr />}
          </Stat>
        </Group>

        <Stack gap={2}>
          {bayes ? (
            <Text size="xs" c="dimmed">
              Bayes ×{bayes.factor.toFixed(2)} (mu={bayes.mu.toFixed(2)}, var=
              {bayes.var.toFixed(2)}, n={bayes.n})
            </Text>
          ) : null}
          <Text size="xs" c="dimmed">
            raw p50 {rawP50 != null ? (fmtMinutes(rawP50) ?? <Nr />) : <Nr />} · raw p90{' '}
            {rawP90 != null ? (fmtMinutes(rawP90) ?? <Nr />) : <Nr />}
          </Text>
        </Stack>

        <Stack gap={2}>
          <Text size="xs" c="dimmed">
            started {fmtTimestamp(lastRow.started_at) ?? <Nr />} · updated{' '}
            {fmtTimestamp(lastRow.ts) ?? <Nr />}
          </Text>
          {lastRow.blocker ? (
            <Text size="xs" c="orange">
              blocker: {lastRow.blocker}
            </Text>
          ) : null}
          {lastRow.note ? (
            <Tooltip label={lastRow.note} multiline maw={420} withArrow>
              <Text size="xs" c="dimmed" lineClamp={2}>
                {lastRow.note}
              </Text>
            </Tooltip>
          ) : null}
        </Stack>
      </Stack>
    </Card>
  );
}
