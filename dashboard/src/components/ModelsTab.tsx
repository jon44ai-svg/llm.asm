import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import {
  Badge,
  Card,
  Group,
  ScrollArea,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Title,
} from '@mantine/core';
import type { ModelEntry, ModelsData } from '../data/types';
import { fmtBytes, fmtTimestamp, fmtTps } from '../lib/format';
import { Nr } from './Shared';

type ModelFilter = 'all' | 'supported' | 'unsupported';

function statusColor(status: string | null): string {
  if (!status) return 'gray';
  const s = status.toLowerCase();
  if (s === 'supported') return 'teal';
  if (s.includes('worktree')) return 'yellow';
  if (s.includes('unsupported') || s.includes('not')) return 'red';
  return 'blue';
}

function isSupported(model: ModelEntry): boolean {
  const status = (model.status ?? '').toLowerCase();
  return status === 'supported' || status === 'supported-in-worktree';
}

function ModelCard({ model }: { model: ModelEntry }): ReactNode {
  return (
    <Card withBorder padding="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" align="flex-start" wrap="wrap">
          <Stack gap={2}>
            <Text fw={700} style={{ wordBreak: 'break-word' }}>
              {model.id}
            </Text>
            <Text size="sm" c="dimmed">
              {model.family ?? 'n/r'} · {model.params ?? 'n/r'} · {model.arch ?? 'n/r'}
            </Text>
          </Stack>
          <Badge color={statusColor(model.status)} variant="light">
            {model.status ?? 'n/r'}
          </Badge>
        </Group>

        <Group gap="xs" wrap="wrap">
          <Badge variant="outline" color="gray">
            quant {model.quant ?? 'n/r'}
          </Badge>
          <Badge variant="outline" color={model.qk_norm ? 'teal' : 'gray'}>
            q/k-norm {model.qk_norm == null ? 'n/r' : model.qk_norm ? 'yes' : 'no'}
          </Badge>
        </Group>

        <Stack gap={2}>
          <Text size="sm">
            artifact {fmtBytes(model.bytes) ?? <Nr />}
            {model.artifact ? (
              <Text span size="xs" c="dimmed">
                {' · '}
                {model.artifact}
              </Text>
            ) : null}
          </Text>
          <Text size="sm">
            correctness:{' '}
            {model.results.correctness ?? <Nr label="correctness not recorded" />}
          </Text>
          <Text size="sm" c="dimmed">
            prefill{' '}
            {fmtTps(model.results.prefill_tps) ? (
              `${fmtTps(model.results.prefill_tps)} tok/s`
            ) : (
              <Nr />
            )}{' '}
            · decode{' '}
            {fmtTps(model.results.decode_tps) ? (
              `${fmtTps(model.results.decode_tps)} tok/s`
            ) : (
              <Nr />
            )}
          </Text>
          {model.notes ? (
            <Text size="xs" c="dimmed">
              {model.notes}
            </Text>
          ) : null}
        </Stack>
      </Stack>
    </Card>
  );
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((v): v is string => typeof v === 'string');
}

function engineSummary(engines: ModelsData['engines']): string[] {
  if (!engines) return [];
  const lines: string[] = [];
  for (const [name, info] of Object.entries(engines)) {
    const chunks: string[] = [`${name}:`];
    if (info && typeof info === 'object') {
      const record = info as Record<string, unknown>;
      const arch = stringList(record.arch);
      const quants = stringList(record.quants);
      const headers = stringList(record.header_versions);
      const status = record.status;
      const note = record.note;
      const templates = record.chat_templates;
      if (arch.length > 0) chunks.push(`arch ${arch.join(', ')}`);
      if (quants.length > 0) chunks.push(`quants ${quants.join(', ')}`);
      if (headers.length > 0) chunks.push(`headers ${headers.join(', ')}`);
      if (typeof status === 'string') chunks.push(status);
      if (typeof templates === 'string') chunks.push(templates);
      if (typeof note === 'string') chunks.push(note);
    }
    lines.push(chunks.join(' · '));
  }
  return lines;
}

export function ModelsTab({ models }: { models: ModelsData }): ReactNode {
  const [filter, setFilter] = useState<ModelFilter>('all');
  const counts = useMemo(
    () => ({
      supported: models.models.filter(isSupported).length,
      unsupported: models.unsupported.length,
    }),
    [models],
  );

  const filterTabs: { value: ModelFilter; label: string }[] = [
    { value: 'all', label: `All (${models.models.length})` },
    { value: 'supported', label: `Supported (${counts.supported})` },
    { value: 'unsupported', label: `Unsupported (${counts.unsupported})` },
  ];
  const engineLines = engineSummary(models.engines);

  return (
    <Stack gap="lg">
      <Group justify="space-between" align="center" wrap="wrap">
        <Title order={3}>Models</Title>
        <SegmentedControl
          value={filter}
          onChange={(v) => setFilter(v as ModelFilter)}
          data={filterTabs}
          aria-label="Filter models by support status"
        />
      </Group>

      {engineLines.length > 0 ? (
        <Card withBorder padding="md" radius="md">
          <Stack gap={4}>
            <Title order={5}>Engine capabilities</Title>
            {engineLines.map((line) => (
              <Text key={line} size="sm" c="dimmed">
                {line}
              </Text>
            ))}
            {models.host ? (
              <Text size="xs" c="dimmed">
                host: {models.host.cpu ?? 'n/r'} · {models.host.ram_gib ?? 'n/r'} GiB RAM ·{' '}
                {models.host.os ?? 'n/r'}
              </Text>
            ) : null}
          </Stack>
        </Card>
      ) : null}

      {(filter === 'all' || filter === 'supported') && (
        <Stack gap="md">
          <Title order={4}>Supported models</Title>
          {models.models.length === 0 ? (
            <Text c="dimmed">
              No models recorded <Nr /> — run <code>pnpm sync</code> to import{' '}
              <code>models.json</code>.
            </Text>
          ) : (
            <>
              <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="md">
                {models.models.map((model) => (
                  <ModelCard key={model.id} model={model} />
                ))}
              </SimpleGrid>

              <ScrollArea>
                <Table striped highlightOnHover miw={720}>
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Model</Table.Th>
                      <Table.Th>Family</Table.Th>
                      <Table.Th>Params</Table.Th>
                      <Table.Th>Arch</Table.Th>
                      <Table.Th>Quant</Table.Th>
                      <Table.Th>q/k-norm</Table.Th>
                      <Table.Th>Artifact</Table.Th>
                      <Table.Th>Status</Table.Th>
                      <Table.Th>Measured</Table.Th>
                      <Table.Th>Prefill tok/s</Table.Th>
                      <Table.Th>Decode tok/s</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {models.models.map((model) => (
                      <Table.Tr key={model.id}>
                        <Table.Td>{model.id}</Table.Td>
                        <Table.Td>{model.family ?? <Nr />}</Table.Td>
                        <Table.Td>{model.params ?? <Nr />}</Table.Td>
                        <Table.Td>{model.arch ?? <Nr />}</Table.Td>
                        <Table.Td>{model.quant ?? <Nr />}</Table.Td>
                        <Table.Td>
                          {model.qk_norm == null ? <Nr /> : model.qk_norm ? 'yes' : 'no'}
                        </Table.Td>
                        <Table.Td>{fmtBytes(model.bytes) ?? <Nr />}</Table.Td>
                        <Table.Td>
                          <Badge color={statusColor(model.status)} variant="light">
                            {model.status ?? 'n/r'}
                          </Badge>
                        </Table.Td>
                        <Table.Td>
                          {model.results.measured == null ? (
                            <Nr />
                          ) : model.results.measured ? (
                            `yes · ${fmtTimestamp(model.results.measured_at) ?? 'n/r'}`
                          ) : (
                            'no'
                          )}
                        </Table.Td>
                        <Table.Td>{fmtTps(model.results.prefill_tps) ?? <Nr />}</Table.Td>
                        <Table.Td>{fmtTps(model.results.decode_tps) ?? <Nr />}</Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </ScrollArea>
            </>
          )}
        </Stack>
      )}

      {(filter === 'all' || filter === 'unsupported') && (
        <Stack gap="md">
          <Title order={4}>Not supported (and why)</Title>
          {models.unsupported.length === 0 ? (
            <Text c="dimmed">No unsupported models recorded.</Text>
          ) : (
            <Stack gap="xs">
              {models.unsupported.map((u) => (
                <Card key={u.id} withBorder padding="sm" radius="md">
                  <Group justify="space-between" align="flex-start" wrap="wrap">
                    <Stack gap={2}>
                      <Text fw={600}>{u.id}</Text>
                      <Text size="sm" c="dimmed">
                        {u.why ?? <Nr label="reason not recorded" />}
                      </Text>
                      {u.evidence ? (
                        <Text size="xs" c="dimmed">
                          evidence: {u.evidence}
                        </Text>
                      ) : null}
                    </Stack>
                    <Badge color="red" variant="light">
                      unsupported
                    </Badge>
                  </Group>
                </Card>
              ))}
            </Stack>
          )}
        </Stack>
      )}
    </Stack>
  );
}
