import type { ReactNode } from 'react';
import {
  Badge,
  Card,
  Group,
  ScrollArea,
  Stack,
  Table,
  Text,
  Title,
  Tooltip,
} from '@mantine/core';
import type { BenchData, BenchRun, Top5Data } from '../data/types';
import { fmtBytes, fmtInt, fmtMb, fmtTps } from '../lib/format';
import { DecodeBar, Nr } from './Shared';

/** Normalized join key: lowercase, strip "-", so q8_0/q8-0/Q8_0 all collide. */
function normId(id: string | null | undefined): string {
  return (id ?? '').toLowerCase().replace(/-/g, '');
}

function isQuantMismatch(quantMatch: boolean | string | null): boolean {
  if (quantMatch === false) return true;
  if (typeof quantMatch === 'string') {
    return quantMatch.trim().toLowerCase().startsWith('no');
  }
  return false;
}

/** Latest run per normalized model id (newest measured_at wins). */
function latestByIndex(runs: BenchRun[]): Map<string, BenchRun> {
  const index = new Map<string, BenchRun>();
  for (const run of runs) {
    const key = normId(run.model_id);
    if (!key) continue;
    const existing = index.get(key);
    if (
      !existing ||
      (run.measured_at ?? '') >= (existing.measured_at ?? '') ||
      ((run.measured_at ?? '') === (existing.measured_at ?? '') &&
        (run.decode_tps ?? -Infinity) > (existing.decode_tps ?? -Infinity))
    ) {
      index.set(key, run);
    }
  }
  return index;
}

function tpsCell(value: number | null): ReactNode {
  const formatted = fmtTps(value);
  return formatted == null ? <Nr /> : formatted;
}

function protocolText(protocol: BenchData['protocol']): string | null {
  if (!protocol) return null;
  const parts: string[] = [];
  if (protocol.warmup_runs != null) parts.push(`warmup ${fmtInt(protocol.warmup_runs) ?? ''}`);
  if (protocol.measured_reps != null)
    parts.push(`reps ${fmtInt(protocol.measured_reps) ?? ''}`);
  if (protocol.statistic) parts.push(`statistic ${protocol.statistic}`);
  if (protocol.gate) parts.push(`gate: ${protocol.gate}`);
  if (protocol.prompt) parts.push(protocol.prompt);
  if (protocol.noise) parts.push(protocol.noise);
  return parts.length > 0 ? parts.join(' · ') : null;
}

export function BenchmarksTab({
  top5,
  benchLlmasm,
  benchLlamacpp,
}: {
  top5: Top5Data;
  benchLlmasm: BenchData;
  benchLlamacpp: BenchData;
}): ReactNode {
  const llmasmIndex = latestByIndex(benchLlmasm.runs);
  const llamacppIndex = latestByIndex(benchLlamacpp.runs);
  const models = [...top5.models].sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0));
  const protocolLlmasm = protocolText(benchLlmasm.protocol);
  const protocolLlamacpp = protocolText(benchLlamacpp.protocol);

  return (
    <Stack gap="lg">
      <Stack gap={4}>
        <Title order={3}>Benchmarks — top 5 comparison</Title>
        {top5.criteria ? (
          <Text size="sm" c="dimmed">
            criteria: {top5.criteria}
          </Text>
        ) : null}
      </Stack>

      <Card withBorder padding="md" radius="md">
        <Stack gap="sm">
          <Title order={5}>Decode tok/s by engine (row-scaled)</Title>
          {models.length === 0 ? (
            <Text c="dimmed">
              No top-5 models recorded <Nr /> — run <code>pnpm sync</code> to import{' '}
              <code>top5.json</code>.
            </Text>
          ) : (
            models.map((model) => {
              const key = normId(model.id);
              const a = llmasmIndex.get(key);
              const b = llamacppIndex.get(key);
              const max = Math.max(a?.decode_tps ?? -Infinity, b?.decode_tps ?? -Infinity);
              const rowMax = Number.isFinite(max) ? max : null;
              return (
                <Stack key={model.id} gap={4}>
                  <Group gap="xs" wrap="wrap" align="center">
                    <Text fw={600} size="sm">
                      #{model.rank ?? 'n/r'} {model.id}
                    </Text>
                    {isQuantMismatch(model.quant_match) ? (
                      <Badge size="sm" color="orange">
                        quant mismatch
                      </Badge>
                    ) : null}
                  </Group>
                  <DecodeBar value={a?.decode_tps ?? null} max={rowMax} color="blue" label="llmasm" />
                  <DecodeBar
                    value={b?.decode_tps ?? null}
                    max={rowMax}
                    color="teal"
                    label="llama.cpp"
                  />
                </Stack>
              );
            })
          )}
          <Text size="xs" c="dimmed">
            Bars are scaled to the larger decode rate in each row. Missing bars mean no run was
            recorded for that engine.
          </Text>
        </Stack>
      </Card>

      <ScrollArea>
        <Table striped highlightOnHover miw={860}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Model</Table.Th>
              <Table.Th>Quant</Table.Th>
              <Table.Th>Prefill tok/s</Table.Th>
              <Table.Th>Decode tok/s</Table.Th>
              <Table.Th>Artifact</Table.Th>
              <Table.Th>RAM (RSS)</Table.Th>
              <Table.Th>Threads</Table.Th>
              <Table.Th>Measured</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {models.flatMap((model) => {
              const key = normId(model.id);
              const a = llmasmIndex.get(key);
              const b = llamacppIndex.get(key);
              const mismatch = isQuantMismatch(model.quant_match);
              const makeRow = (run: BenchRun | undefined, engineLabel: string): ReactNode => (
                <Table.Tr key={`${model.id}-${engineLabel}`}>
                  <Table.Td>
                    <Stack gap={2}>
                      <Text size="sm" fw={600}>
                        {model.id}
                      </Text>
                      {mismatch ? (
                        <Badge size="xs" color="orange">
                          quant mismatch
                        </Badge>
                      ) : null}
                    </Stack>
                  </Table.Td>
                  <Table.Td>
                    {run?.quant ? (
                      <Badge variant="light" color={engineLabel === 'llmasm' ? 'blue' : 'teal'}>
                        {run.quant} · {engineLabel}
                      </Badge>
                    ) : (
                      <Nr />
                    )}
                  </Table.Td>
                  <Table.Td>{tpsCell(run?.prefill_tps ?? null)}</Table.Td>
                  <Table.Td>{tpsCell(run?.decode_tps ?? null)}</Table.Td>
                  <Table.Td>{fmtBytes(run?.model_bytes ?? null) ?? <Nr />}</Table.Td>
                  <Table.Td>{fmtMb(run?.rss_mb ?? null) ?? <Nr />}</Table.Td>
                  <Table.Td>{fmtInt(run?.threads ?? null) ?? <Nr />}</Table.Td>
                  <Table.Td>
                    {run?.measured_at ? run.measured_at : <Nr label="no run recorded" />}
                    {run?.loaded === true ? (
                      <Badge size="xs" color="yellow" variant="light" ml={4}>
                        loaded
                      </Badge>
                    ) : null}
                  </Table.Td>
                </Table.Tr>
              );
              return [makeRow(a, 'llmasm'), makeRow(b, 'llama.cpp')];
            })}
          </Table.Tbody>
        </Table>
      </ScrollArea>

      <Card withBorder padding="md" radius="md">
        <Stack gap="xs">
          <Title order={5}>Protocol &amp; reading the numbers</Title>
          {protocolLlmasm ? (
            <Text size="sm" c="dimmed">
              <Text span fw={600}>
                llmasm:
              </Text>{' '}
              {protocolLlmasm}
            </Text>
          ) : (
            <Text size="sm" c="dimmed">
              llmasm protocol <Nr label="protocol not recorded" />
            </Text>
          )}
          {protocolLlamacpp ? (
            <Text size="sm" c="dimmed">
              <Text span fw={600}>
                llama.cpp:
              </Text>{' '}
              {protocolLlamacpp}
            </Text>
          ) : (
            <Text size="sm" c="dimmed">
              llama.cpp protocol <Nr label="protocol not recorded" />
            </Text>
          )}
          <Text size="sm" c="dimmed">
            <Tooltip label="not recorded in logs" withArrow>
              <Text span fw={600} inherit>
                n/r
              </Text>
            </Tooltip>{' '}
            means the value was never written to a log file — it is not zero and is never
            estimated or interpolated.
          </Text>
          {top5.gaps.length > 0 ? (
            <Stack gap={2}>
              <Text size="sm" fw={600}>
                Known gaps
              </Text>
              {top5.gaps.map((gap) => (
                <Text key={gap} size="sm" c="dimmed">
                  · {gap}
                </Text>
              ))}
            </Stack>
          ) : null}
        </Stack>
      </Card>
    </Stack>
  );
}
