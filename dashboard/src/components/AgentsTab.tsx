import type { ReactNode } from 'react';
import {
  Badge,
  Card,
  Group,
  ScrollArea,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Title,
} from '@mantine/core';
import { IconClock } from '@tabler/icons-react';
import type { AgentRun, AgentTokens } from '../data/types';
import {
  fmtCompact,
  fmtHmsFromMinutes,
  fmtInt,
  fmtMinutes,
  fmtUsd,
  parseTime,
} from '../lib/format';
import { Nr, TokenBar } from './Shared';
import { useNow } from '../lib/useNow';

/**
 * Live tick for a running agent, or null when inert (not running, or no
 * started_at recorded). `active_min` is the canonical recorded run time; the
 * ticker adds ONLY (now − started_at) minutes since that recorded start — it
 * never re-derives time from estimates.elapsed_min (legacy per-row field).
 */
function liveElapsedMin(run: AgentRun, nowMs: number): number | null {
  if (run.status !== 'running') return null;
  const start = parseTime(run.started_at);
  if (start == null) return null;
  const elapsedMin = (nowMs - start) / 60_000;
  if (!Number.isFinite(elapsedMin) || elapsedMin < 0) return null;
  const base = run.active_min ?? 0;
  return base + elapsedMin;
}

function statusColor(status: string | null): string {
  if (!status) return 'gray';
  const s = status.toLowerCase();
  if (s === 'done' || s === 'complete' || s === 'completed') return 'teal';
  if (s === 'running') return 'green';
  if (s === 'queued' || s === 'pending') return 'yellow';
  return 'blue';
}

function tokenCell(value: number | null): ReactNode {
  const formatted = fmtCompact(value);
  return formatted == null ? <Nr /> : formatted;
}

function AgentCard({
  run,
  tokens,
  nowMs,
}: {
  run: AgentRun;
  tokens: AgentTokens | undefined;
  nowMs: number;
}): ReactNode {
  const isRunning = run.status === 'running';
  const liveMin = liveElapsedMin(run, nowMs);
  const displayMin = liveMin ?? run.active_min;
  const timer = fmtHmsFromMinutes(displayMin);
  const hasOffline = run.offline_min != null && run.wall_min != null;
  const launches = Array.isArray(run.launches) ? run.launches : [];

  return (
    <Card withBorder padding="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start" wrap="wrap">
          <Stack gap={2}>
            <Group gap="xs" wrap="wrap">
              <Text fw={700} tt="uppercase">
                {run.ws}
              </Text>
              <Badge size="sm" color={statusColor(run.status)} variant="light">
                {run.status ?? 'n/r'}
              </Badge>
              {isRunning ? (
                <Badge size="sm" color="green">
                  live
                </Badge>
              ) : null}
            </Group>
            <Text size="xs" c="dimmed">
              {tokens?.agent_type ?? 'agent type n/r'}
            </Text>
          </Stack>
          <Stack gap={0} align="flex-end">
            <Group gap={4} align="center" wrap="nowrap">
              <IconClock size={16} aria-hidden />
              <Text ff="monospace" fw={700} size="lg" lh={1}>
                {timer ?? <Nr />}
              </Text>
            </Group>
            <Text size="xs" c="dimmed">
              {liveMin != null ? 'active + live (offline excluded)' : 'active (offline excluded)'}
            </Text>
          </Stack>
        </Group>

        {isRunning ? (
          <Text size="xs" c="dimmed">
            {liveMin != null
              ? `active + live · recorded active ${fmtMinutes(run.active_min) ?? 'n/r'} + (now − started_at)`
              : 'running — no start timestamp recorded, showing recorded active time (inert)'}
          </Text>
        ) : null}

        {hasOffline ? (
          <Text size="sm" c="dimmed">
            wall {fmtMinutes(run.wall_min)} · offline {fmtMinutes(run.offline_min)} excluded
          </Text>
        ) : (
          <Badge size="sm" variant="light" color="gray">
            offline n/r
          </Badge>
        )}

        {launches.length > 0 ? (
          <Stack gap={2}>
            <Text size="xs" fw={600} tt="uppercase" c="dimmed">
              Launches
            </Text>
            {launches.map((launch, i) => (
              <Group key={`${launch.label ?? 'launch'}-${i}`} justify="space-between" wrap="wrap">
                <Text size="sm">{launch.label ?? `launch ${i + 1}`}</Text>
                <Text size="sm" ff="monospace" c="dimmed">
                  {fmtHmsFromMinutes(launch.active_min) ?? 'n/r'}
                </Text>
              </Group>
            ))}
          </Stack>
        ) : null}

        <TokenBar tokens={tokens} />

        <Group gap="lg" wrap="wrap">
          <Stack gap={0}>
            <Text size="xs" c="dimmed" tt="uppercase">
              tokens total
            </Text>
            <Text fw={600}>{tokenCell(tokens?.total_tokens ?? null)}</Text>
          </Stack>
          <Stack gap={0}>
            <Text size="xs" c="dimmed" tt="uppercase">
              tool uses
            </Text>
            <Text fw={600}>{fmtInt(tokens?.tool_uses ?? null) ?? <Nr />}</Text>
          </Stack>
          <Stack gap={0}>
            <Text size="xs" c="dimmed" tt="uppercase">
              actual $
            </Text>
            <Text fw={600}>{fmtUsd(tokens?.actual_usd ?? null) ?? <Nr />}</Text>
          </Stack>
          <Stack gap={0}>
            <Text size="xs" c="dimmed" tt="uppercase">
              priced-equiv $
            </Text>
            <Text fw={600} c="dimmed">
              {fmtUsd(tokens?.priced_equiv_usd ?? null) ?? <Nr />}
            </Text>
          </Stack>
        </Group>

        <Group gap="md" wrap="wrap">
          <Text size="sm">
            in {tokenCell(tokens?.input_tokens ?? null)}
          </Text>
          <Text size="sm">
            out {tokenCell(tokens?.output_tokens ?? null)}
          </Text>
          <Text size="sm">
            cache-r {tokenCell(tokens?.cache_read_tokens ?? null)}
          </Text>
          <Text size="sm">
            cache-w {tokenCell(tokens?.cache_write_tokens ?? null)}
          </Text>
        </Group>
      </Stack>
    </Card>
  );
}

export function AgentsTab({
  agentRuns,
  tokens,
  method,
}: {
  agentRuns: AgentRun[];
  tokens: AgentTokens[];
  method: string | null;
}): ReactNode {
  const nowMs = useNow();

  const tokensByWs = new Map<string, AgentTokens>();
  for (const t of tokens) tokensByWs.set(t.ws.toLowerCase(), t);

  const runs = [...agentRuns].sort((a, b) => a.ws.localeCompare(b.ws));
  const anyRunning = runs.some((r) => r.status === 'running');

  return (
    <Stack gap="lg">
      <Stack gap={4}>
        <Title order={3}>Agents — stopwatch</Title>
        <Text size="sm" c="dimmed">
          The timer shows <Text span fw={600} inherit>active</Text> time only (canonical{' '}
          <code>agent-runs.json</code> <code>active_min</code>; estimates{' '}
          <code>elapsed_min</code> is legacy per-row only); offline wall-clock gaps are never
          counted. A live ticker adds only <code>now − started_at</code> for agents marked{' '}
          <code>running</code> with a recorded start time — labelled “active + live”; with no{' '}
          <code>started_at</code> it is inert.
        </Text>
        {method ? (
          <Text size="xs" c="dimmed">
            {method}
          </Text>
        ) : null}
        {anyRunning ? (
          <Text size="xs" c="dimmed">
            Tip: the ticker updates once per second while this tab is open.
          </Text>
        ) : null}
      </Stack>

      {runs.length === 0 ? (
        <Text c="dimmed">
          No agent runs recorded <Nr /> — run <code>pnpm sync</code> to import{' '}
          <code>agent-runs.json</code>.
        </Text>
      ) : (
        <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="md">
          {runs.map((run) => (
            <AgentCard
              key={run.ws}
              run={run}
              tokens={tokensByWs.get(run.ws.toLowerCase())}
              nowMs={nowMs}
            />
          ))}
        </SimpleGrid>
      )}

      {tokens.length > 0 ? (
        <Stack gap="sm">
          <Title order={4}>Token splits by agent</Title>
          <ScrollArea>
            <Table striped highlightOnHover miw={720}>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>WS</Table.Th>
                  <Table.Th>Agent type</Table.Th>
                  <Table.Th>Total</Table.Th>
                  <Table.Th>Input</Table.Th>
                  <Table.Th>Output</Table.Th>
                  <Table.Th>Cache read</Table.Th>
                  <Table.Th>Cache write</Table.Th>
                  <Table.Th>Tool uses</Table.Th>
                  <Table.Th>Actual $</Table.Th>
                  <Table.Th>Priced-equiv $</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {tokens.map((t) => (
                  <Table.Tr key={t.ws}>
                    <Table.Td tt="uppercase" fw={600}>
                      {t.ws}
                    </Table.Td>
                    <Table.Td>{t.agent_type ?? <Nr />}</Table.Td>
                    <Table.Td>{tokenCell(t.total_tokens)}</Table.Td>
                    <Table.Td>{tokenCell(t.input_tokens)}</Table.Td>
                    <Table.Td>{tokenCell(t.output_tokens)}</Table.Td>
                    <Table.Td>{tokenCell(t.cache_read_tokens)}</Table.Td>
                    <Table.Td>{tokenCell(t.cache_write_tokens)}</Table.Td>
                    <Table.Td>{fmtInt(t.tool_uses) ?? <Nr />}</Table.Td>
                    <Table.Td>{fmtUsd(t.actual_usd) ?? <Nr />}</Table.Td>
                    <Table.Td>{fmtUsd(t.priced_equiv_usd) ?? <Nr />}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </ScrollArea>
        </Stack>
      ) : null}
    </Stack>
  );
}
