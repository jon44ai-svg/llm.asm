import type { ReactNode } from 'react';
import { Badge, Box, Card, Group, Progress, Stack, Text, Tooltip } from '@mantine/core';
import type { AgentTokens, EstimateRow } from '../data/types';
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

/** Token split (input/output/cache) — only renders when data exists. */
export function TokenBar({ tokens }: { tokens: AgentTokens | undefined }): ReactNode {
  if (!tokens) return null;
  const input = tokens.input_tokens ?? 0;
  const output = tokens.output_tokens ?? 0;
  const cache = (tokens.cache_read_tokens ?? 0) + (tokens.cache_write_tokens ?? 0);
  const total = input + output + cache;
  if (total <= 0) return null;

  const seg = (value: number, color: string, key: string): ReactNode => (
    <Box
      key={key}
      style={{
        flex: `${Math.max(value, 0.0001)} 1 0%`,
        height: '100%',
        background: `var(--mantine-color-${color}-6)`,
      }}
    />
  );

  return (
    <Stack gap={4}>
      <Box style={{ display: 'flex', height: 8, borderRadius: 4, overflow: 'hidden' }}>
        {seg(input, 'blue', 'in')}
        {seg(output, 'teal', 'out')}
        {seg(cache, 'grape', 'cache')}
      </Box>
      <Group gap="md" wrap="wrap">
        <LegendDot color="blue" label={`in ${fmtCompact(tokens.input_tokens) ?? 'n/r'}`} />
        <LegendDot color="teal" label={`out ${fmtCompact(tokens.output_tokens) ?? 'n/r'}`} />
        <LegendDot
          color="grape"
          label={`cache ${fmtCompact(cache > 0 ? cache : null) ?? 'n/r'}`}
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
  latest: EstimateRow;
  isDone: boolean;
}

function waveOf(row: EstimateRow): string | null {
  if (row.phase) {
    const text = `${row.phase} ${row.phase_class ?? ''} ${row.note ?? ''}`.toLowerCase();
    if (text.includes('wave 2') || text.includes('wave2')) return 'Wave 2';
    if (text.includes('wave 1') || text.includes('wave1')) return 'Wave 1';
  }
  return null;
}

function bayesOf(row: EstimateRow): number | null {
  const v = row.bayes_factor;
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** One workstream card driven by its latest estimate row. */
export function WsCard({ summary }: { summary: WsSummary }): ReactNode {
  const latest = summary.latest;
  const doneFrac = latest.done_frac;
  const pct =
    doneFrac != null && Number.isFinite(doneFrac)
      ? Math.max(0, Math.min(100, doneFrac * 100))
      : null;
  const wave = waveOf(latest);
  const bayes = bayesOf(latest);

  return (
    <Card withBorder padding="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" align="flex-start" wrap="wrap">
          <Stack gap={2}>
            <Group gap="xs" wrap="wrap">
              <Text fw={700} tt="uppercase">
                {summary.ws}
              </Text>
              {wave ? (
                <Badge size="sm" variant="light" color="grape">
                  {wave}
                </Badge>
              ) : null}
              {summary.isDone ? (
                <Badge size="sm" color="teal">
                  done
                </Badge>
              ) : (
                <Badge size="sm" variant="light" color="blue">
                  in progress
                </Badge>
              )}
            </Group>
            <Text size="sm" c="dimmed">
              {latest.phase ?? 'n/r'}
              {latest.phase_class ? ` · ${latest.phase_class}` : ''}
            </Text>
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
                  background: summary.isDone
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
            {fmtMinutes(latest.est_min_p50) ?? <Nr />}
          </Stat>
          <Stat label="p90 remaining">
            {fmtMinutes(latest.est_min_p90) ?? <Nr />}
          </Stat>
          {bayes != null ? (
            <Stat label="bayesian factor">×{bayes.toFixed(2)}</Stat>
          ) : null}
        </Group>

        <Stack gap={2}>
          <Text size="xs" c="dimmed">
            started {fmtTimestamp(latest.started_at) ?? <Nr />} · updated{' '}
            {fmtTimestamp(latest.ts) ?? <Nr />}
          </Text>
          {latest.blocker ? (
            <Text size="xs" c="orange">
              blocker: {latest.blocker}
            </Text>
          ) : null}
          {latest.note ? (
            <Tooltip label={latest.note} multiline maw={420} withArrow>
              <Text size="xs" c="dimmed" lineClamp={2}>
                {latest.note}
              </Text>
            </Tooltip>
          ) : null}
        </Stack>
      </Stack>
    </Card>
  );
}
