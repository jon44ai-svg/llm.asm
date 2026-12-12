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
} from '@mantine/core';
import type { EstimateRow } from '../data/types';
import { fmtMinutes, fmtSigned, fmtTimestamp } from '../lib/format';
import { Nr } from './Shared';

function errorColor(cause: string | null): string {
  if (!cause) return 'gray';
  const c = cause.toLowerCase();
  if (c === 'accurate') return 'teal';
  if (c.includes('infra') || c.includes('host') || c.includes('crash')) return 'orange';
  if (c.includes('scope') || c.includes('unknown') || c.includes('oracle')) return 'yellow';
  return 'blue';
}

function LessonCard({ row }: { row: EstimateRow }): ReactNode {
  return (
    <Card withBorder padding="md" radius="md">
      <Stack gap="xs">
        <Group gap="xs" wrap="wrap" align="center">
          <Badge variant="light" color="grape" tt="uppercase">
            {row.ws ?? 'n/r'}
          </Badge>
          {row.error_cause ? (
            <Badge color={errorColor(row.error_cause)} variant="light">
              {row.error_cause}
            </Badge>
          ) : null}
          <Text size="xs" c="dimmed">
            {fmtTimestamp(row.ts) ?? 'n/r'}
            {row.phase ? ` · ${row.phase}` : ''}
          </Text>
        </Group>
        <Text size="sm">{row.note ?? <Nr label="lesson text not recorded" />}</Text>
        <Text size="xs" c="dimmed">
          agent {row.agent ?? 'n/r'}
          {row.phase_class ? ` · ${row.phase_class}` : ''}
        </Text>
      </Stack>
    </Card>
  );
}

export function LessonsTab({ estimates }: { estimates: EstimateRow[] }): ReactNode {
  const lessons = estimates
    .filter((r) => r.kind === 'lesson')
    .sort((a, b) => (b.ts ?? '').localeCompare(a.ts ?? ''));
  const actuals = estimates
    .filter((r) => r.kind === 'actual')
    .sort((a, b) => (b.ts ?? '').localeCompare(a.ts ?? ''));

  return (
    <Stack gap="lg">
      <Stack gap={4}>
        <Title order={3}>Lessons &amp; actuals</Title>
        <Text size="sm" c="dimmed">
          Lessons are the durable rules written down after a run; actuals are the scored
          forecasts (actual vs p50, with the signed error and its cause). Newest first.
        </Text>
      </Stack>

      <Stack gap="md">
        <Title order={4}>Lessons ({lessons.length})</Title>
        {lessons.length === 0 ? (
          <Text c="dimmed">
            No lesson rows recorded <Nr /> — run <code>pnpm sync</code> to import{' '}
            <code>estimates.jsonl</code>.
          </Text>
        ) : (
          lessons.map((row, i) => <LessonCard key={`${row.ws}-${row.ts}-${i}`} row={row} />)
        )}
      </Stack>

      <Stack gap="sm">
        <Title order={4}>Actuals vs estimate ({actuals.length})</Title>
        {actuals.length === 0 ? (
          <Text c="dimmed">
            No actual rows recorded <Nr />.
          </Text>
        ) : (
          <ScrollArea>
            <Table striped highlightOnHover miw={760}>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>WS</Table.Th>
                  <Table.Th>Phase</Table.Th>
                  <Table.Th>Actual</Table.Th>
                  <Table.Th>p50</Table.Th>
                  <Table.Th>Error</Table.Th>
                  <Table.Th>Cause</Table.Th>
                  <Table.Th>When</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {actuals.map((row, i) => (
                  <Table.Tr key={`${row.ws}-${row.ts}-${i}`}>
                    <Table.Td tt="uppercase" fw={600}>
                      {row.ws ?? <Nr />}
                    </Table.Td>
                    <Table.Td>{row.phase ?? <Nr />}</Table.Td>
                    <Table.Td>{fmtMinutes(row.actual_min) ?? <Nr />}</Table.Td>
                    <Table.Td>{fmtMinutes(row.est_min_p50) ?? <Nr />}</Table.Td>
                    <Table.Td>{fmtSigned(row.est_error) ?? <Nr />}</Table.Td>
                    <Table.Td>
                      {row.error_cause ? (
                        <Badge color={errorColor(row.error_cause)} variant="light">
                          {row.error_cause}
                        </Badge>
                      ) : (
                        <Nr />
                      )}
                    </Table.Td>
                    <Table.Td>{fmtTimestamp(row.ts) ?? <Nr />}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </ScrollArea>
        )}
      </Stack>
    </Stack>
  );
}
