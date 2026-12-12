import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import {
  AppShell,
  Badge,
  Burger,
  Container,
  Drawer,
  Group,
  Stack,
  Tabs,
  Text,
  Title,
} from '@mantine/core';
import { useMediaQuery } from '@mantine/hooks';
import { IconActivity, IconBook, IconCpu, IconGauge, IconHome, IconUsers } from '@tabler/icons-react';
import rawData from './data/generated.json';
import type { GeneratedData } from './data/types';
import { fmtCompact, fmtInt } from './lib/format';
import { OverviewTab } from './components/OverviewTab';
import { ModelsTab } from './components/ModelsTab';
import { BenchmarksTab } from './components/BenchmarksTab';
import { AgentsTab } from './components/AgentsTab';
import { LessonsTab } from './components/LessonsTab';
import { DefinitionsTab } from './components/DefinitionsTab';
import { Nr } from './components/Shared';

const DATA = rawData as unknown as GeneratedData;

type TabValue = 'overview' | 'models' | 'benchmarks' | 'agents' | 'lessons' | 'definitions';

const TAB_DEFS: { value: TabValue; label: string; icon: ReactNode }[] = [
  { value: 'overview', label: 'Overview', icon: <IconHome size={16} /> },
  { value: 'models', label: 'Models', icon: <IconCpu size={16} /> },
  { value: 'benchmarks', label: 'Benchmarks', icon: <IconGauge size={16} /> },
  { value: 'agents', label: 'Agents', icon: <IconUsers size={16} /> },
  { value: 'lessons', label: 'Lessons', icon: <IconBook size={16} /> },
  { value: 'definitions', label: 'Definitions', icon: <IconActivity size={16} /> },
];

function programTotals(data: GeneratedData): {
  totalTokens: number | null;
  totalToolUses: number | null;
  doneCount: number;
  totalWs: number;
} {
  const tokens = data.tokens?.agents ?? [];
  const totalTokens = tokens.length > 0 ? tokens.reduce((s, t) => s + (t.total_tokens ?? 0), 0) : null;
  const totalToolUses = tokens.length > 0 ? tokens.reduce((s, t) => s + (t.tool_uses ?? 0), 0) : null;

  const doneWs = new Set<string>();
  const seenWs = new Set<string>();
  for (const row of data.estimates ?? []) {
    if (!row.ws || row.ws === 'program') continue;
    seenWs.add(row.ws);
    if (row.kind === 'actual' && row.actual_min != null) doneWs.add(row.ws);
  }
  return { totalTokens, totalToolUses, doneCount: doneWs.size, totalWs: seenWs.size };
}

export function App(): ReactNode {
  const [activeTab, setActiveTab] = useState<TabValue>('overview');
  const [drawerOpened, setDrawerOpened] = useState(false);
  const isMobile = useMediaQuery('(max-width: 48em)');

  const totals = useMemo(() => programTotals(DATA), []);
  const generatedAt = DATA.generatedAt;

  const handleTabChange = (value: string | null): void => {
    if (value) setActiveTab(value as TabValue);
  };

  const selectFromDrawer = (value: TabValue): void => {
    setActiveTab(value);
    setDrawerOpened(false);
  };

  return (
    <AppShell
      header={{ height: 64 }}
      padding="md"
      styles={{
        main: { backgroundColor: 'var(--mantine-color-body)' },
      }}
    >
      <AppShell.Header>
        <Container size="lg" h="100%">
          <Group justify="space-between" h="100%" wrap="nowrap">
            <Group gap="sm" wrap="nowrap" style={{ minWidth: 0 }}>
              {isMobile ? (
                <Burger
                  opened={drawerOpened}
                  onClick={() => setDrawerOpened((o) => !o)}
                  aria-label="Toggle navigation"
                  size="sm"
                />
              ) : null}
              <Stack gap={0} style={{ minWidth: 0 }}>
                <Title order={4} lineClamp={1}>
                  llm.asm · agent program
                </Title>
                <Group gap="xs" wrap="wrap">
                  <Text size="xs" c="dimmed">
                    data {generatedAt ?? <Nr label="no sync run yet — run pnpm sync" />}
                  </Text>
                  <Text size="xs" c="dimmed">
                    {totals.totalWs > 0 ? `${totals.doneCount}/${totals.totalWs} workstreams done` : <Nr />}
                  </Text>
                  <Text size="xs" c="dimmed">
                    tokens {fmtCompact(totals.totalTokens) ?? <Nr />}
                  </Text>
                  <Text size="xs" c="dimmed">
                    tools {fmtInt(totals.totalToolUses) ?? <Nr />}
                  </Text>
                </Group>
              </Stack>
            </Group>

            {!isMobile ? (
              <Tabs value={activeTab} onChange={handleTabChange} keepMounted={false}>
                <Tabs.List style={{ borderBottom: 'none' }}>
                  {TAB_DEFS.map((tab) => (
                    <Tabs.Tab key={tab.value} value={tab.value} leftSection={tab.icon}>
                      {tab.label}
                    </Tabs.Tab>
                  ))}
                </Tabs.List>
              </Tabs>
            ) : (
              <Badge variant="light" color="blue">
                {TAB_DEFS.find((t) => t.value === activeTab)?.label ?? activeTab}
              </Badge>
            )}
          </Group>
        </Container>
      </AppShell.Header>

      <Drawer
        opened={drawerOpened}
        onClose={() => setDrawerOpened(false)}
        title="llm.asm · agent program"
        padding="md"
        size="xs"
      >
        <Stack gap="xs">
          {TAB_DEFS.map((tab) => (
            <Group
              key={tab.value}
              gap="sm"
              align="center"
              onClick={() => selectFromDrawer(tab.value)}
              role="button"
              tabIndex={0}
              aria-label={`Open ${tab.label} tab`}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  selectFromDrawer(tab.value);
                }
              }}
              style={{
                cursor: 'pointer',
                padding: '8px 10px',
                borderRadius: 8,
                background:
                  activeTab === tab.value
                    ? 'var(--mantine-color-blue-light)'
                    : 'transparent',
              }}
            >
              {tab.icon}
              <Text fw={activeTab === tab.value ? 600 : 400}>{tab.label}</Text>
            </Group>
          ))}
        </Stack>
      </Drawer>

      <AppShell.Main>
        <Container size="lg">
          <Tabs value={activeTab} onChange={handleTabChange} keepMounted={false}>
            <Tabs.Panel value="overview" pt="md">
              <OverviewTab
                estimates={DATA.estimates}
                workstreams={DATA.workstreams}
                tokens={DATA.tokens.agents}
              />
            </Tabs.Panel>
            <Tabs.Panel value="models" pt="md">
              <ModelsTab models={DATA.models} />
            </Tabs.Panel>
            <Tabs.Panel value="benchmarks" pt="md">
              <BenchmarksTab
                top5={DATA.top5}
                benchLlmasm={DATA.benchLlmasm}
                benchLlamacpp={DATA.benchLlamacpp}
              />
            </Tabs.Panel>
            <Tabs.Panel value="agents" pt="md">
              <AgentsTab
                agentRuns={DATA.agentRuns.agents}
                tokens={DATA.tokens.agents}
                method={DATA.agentRuns.method}
              />
            </Tabs.Panel>
            <Tabs.Panel value="lessons" pt="md">
              <LessonsTab estimates={DATA.estimates} />
            </Tabs.Panel>
            <Tabs.Panel value="definitions" pt="md">
              <DefinitionsTab />
            </Tabs.Panel>
          </Tabs>
        </Container>
      </AppShell.Main>
    </AppShell>
  );
}
