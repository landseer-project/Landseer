import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Input } from '@/components/ui/input';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import type { WorkflowMetrics } from '@/lib/api';

// Metrics where a smaller value is better (colour scale is inverted for these).
const LOWER_IS_BETTER = /attack_success_rate|demographic_parity|equalized_odds|^fingerprinting$|mia_auc|fpr_at/;

// Shown by default; "All metrics" shows everything the run reported.
const KEY_METRICS = [
  'clean_accuracy',
  'attack_success_rate',
  'pgd_accuracy',
  'fgsm_accuracy',
  'demographic_parity',
  'equalized_odds_diff',
  'fingerprinting',
  'xgbod_train_roc_auc',
  'wmacc_badnets',
  'watermark_accuracy',
  'detection_rate',
  'ood_auc',
  'drop10_score',
];

const ALL = '__all__';
const STAGES = [
  { key: 'pre', label: 'Pre', sep: ' > ' },
  { key: 'in', label: 'In-training', sep: ' + ' },
  { key: 'post', label: 'Post', sep: ' > ' },
  { key: 'deploy', label: 'Deploy', sep: ' + ' },
] as const;

function shortTool(name: string): string {
  return name
    .replace(/^(pre|in|post|deploy)[-_]/, '')
    .replace(/[-_]celeba$/, '')
    .replace(/_/g, '-');
}

// Chain label for one stage; noop tools are hidden except for the in-training stage.
function stageLabel(w: WorkflowMetrics, stage: string, sep: string): string {
  const tools = (w.workflow_tools?.[stage] ?? []).map(shortTool);
  const shown = stage === 'in' ? tools : tools.filter((t) => t !== 'noop');
  return shown.length > 0 ? shown.join(sep) : '–';
}

function prettyName(metric: string): string {
  return metric.replace(/_/g, ' ');
}

function fmt(v: number | null | undefined, metric: string): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '–';
  if (metric === 'fingerprinting' && v !== 0 && Math.abs(v) < 0.001) return v.toExponential(1);
  if (Math.abs(v) >= 100) return v.toFixed(1);
  return v.toFixed(3);
}

interface Row {
  wf: WorkflowMetrics;
  stages: Record<string, string>;
}

export function MetricsExplorer({
  workflows,
  metricNames,
}: {
  workflows: WorkflowMetrics[];
  metricNames: string[];
}) {
  const [metricSet, setMetricSet] = useState<'key' | 'all'>('key');
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [search, setSearch] = useState('');
  const [sortKey, setSortKey] = useState<string>('name');
  const [asc, setAsc] = useState(true);

  const rows: Row[] = useMemo(
    () =>
      workflows.map((wf) => ({
        wf,
        stages: Object.fromEntries(STAGES.map((s) => [s.key, stageLabel(wf, s.key, s.sep)])),
      })),
    [workflows]
  );

  const columns = useMemo(() => {
    const present = new Set(
      metricNames.filter((m) => workflows.some((w) => w.metrics[m] !== null && w.metrics[m] !== undefined))
    );
    if (metricSet === 'all') return [...present].sort();
    return KEY_METRICS.filter((m) => present.has(m));
  }, [metricNames, workflows, metricSet]);

  // Fixed colour scale per column (computed on all rows, so filtering does not shift colours).
  const ranges = useMemo(() => {
    const out: Record<string, { min: number; max: number }> = {};
    for (const m of columns) {
      const vals = workflows.map((w) => w.metrics[m]).filter((v): v is number => typeof v === 'number');
      out[m] = vals.length ? { min: Math.min(...vals), max: Math.max(...vals) } : { min: 0, max: 1 };
    }
    return out;
  }, [columns, workflows]);

  const visible = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = rows.filter(({ wf, stages }) => {
      for (const s of STAGES) {
        const f = filters[s.key];
        if (f && f !== ALL && stages[s.key] !== f) return false;
      }
      if (!q) return true;
      return (
        wf.workflow_name.toLowerCase().includes(q) ||
        STAGES.some((s) => stages[s.key].toLowerCase().includes(q))
      );
    });
    const dir = asc ? 1 : -1;
    return [...filtered].sort((a, b) => {
      if (sortKey === 'name') return a.wf.workflow_name.localeCompare(b.wf.workflow_name) * dir;
      const x = a.wf.metrics[sortKey];
      const y = b.wf.metrics[sortKey];
      if (x === null || x === undefined) return 1; // missing values always last
      if (y === null || y === undefined) return -1;
      return (x - y) * dir;
    });
  }, [rows, filters, search, sortKey, asc]);

  function sortBy(key: string) {
    if (key === sortKey) setAsc(!asc);
    else {
      setSortKey(key);
      // First click sorts best-first: A-Z for names, lowest-first for lower-is-better metrics.
      setAsc(key === 'name' || LOWER_IS_BETTER.test(key));
    }
  }

  const options = (key: string) => [...new Set(rows.map((r) => r.stages[key]))].sort();

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {STAGES.map((s) => (
          <Select
            key={s.key}
            value={filters[s.key] ?? ALL}
            onValueChange={(v) => setFilters((f) => ({ ...f, [s.key]: v }))}
          >
            <SelectTrigger className="w-[190px]">
              <SelectValue placeholder={s.label} />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>{s.label}: all</SelectItem>
              {options(s.key).map((o) => (
                <SelectItem key={o} value={o}>
                  {s.label}: {o}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        ))}
        <Input
          className="w-[200px]"
          placeholder="Search combination or tool..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <Select value={metricSet} onValueChange={(v) => setMetricSet(v as 'key' | 'all')}>
          <SelectTrigger className="w-[160px]">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="key">Key metrics</SelectItem>
            <SelectItem value="all">All metrics</SelectItem>
          </SelectContent>
        </Select>
        <span className="ml-auto text-sm text-muted-foreground">
          {visible.length} of {rows.length} combinations
        </span>
      </div>

      <div className="max-h-[75vh] overflow-auto rounded-md border">
        <table className="w-max min-w-full border-collapse text-sm">
          <thead>
            <tr>
              <th
                className="sticky left-0 top-0 z-30 cursor-pointer whitespace-nowrap border-b bg-background px-2 py-2 text-left"
                onClick={() => sortBy('name')}
              >
                Combo{sortKey === 'name' ? (asc ? ' ▲' : ' ▼') : ''}
              </th>
              {STAGES.map((s) => (
                <th key={s.key} className="sticky top-0 z-20 whitespace-nowrap border-b bg-background px-2 py-2 text-left">
                  {s.label}
                </th>
              ))}
              {columns.map((m) => (
                <th
                  key={m}
                  title={LOWER_IS_BETTER.test(m) ? 'lower is better' : 'higher is better'}
                  className="sticky top-0 z-20 cursor-pointer whitespace-nowrap border-b bg-background px-2 py-2 text-right font-medium hover:text-primary"
                  onClick={() => sortBy(m)}
                >
                  {prettyName(m)}
                  {LOWER_IS_BETTER.test(m) ? ' ↓' : ''}
                  {sortKey === m ? (asc ? ' ▲' : ' ▼') : ''}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visible.map(({ wf, stages }) => (
              <tr key={wf.workflow_id} className={wf.is_baseline ? 'bg-amber-500/10' : ''}>
                <td className="sticky left-0 z-10 whitespace-nowrap border-b bg-background px-2 py-1.5 font-mono text-xs">
                  <Link to={`/workflows/${wf.workflow_id}`} className="hover:underline">
                    {wf.workflow_name}
                  </Link>
                  {wf.is_baseline && <span className="ml-1 text-amber-600">baseline</span>}
                </td>
                {STAGES.map((s) => (
                  <td key={s.key} className="whitespace-nowrap border-b px-2 py-1.5">
                    <span className="rounded-full border px-2 py-0.5 text-xs">{stages[s.key]}</span>
                  </td>
                ))}
                {columns.map((m) => {
                  const v = wf.metrics[m];
                  const r = ranges[m];
                  let bg: string | undefined;
                  if (typeof v === 'number' && r.max > r.min) {
                    let t = (v - r.min) / (r.max - r.min);
                    if (LOWER_IS_BETTER.test(m)) t = 1 - t;
                    bg = `rgba(59, 130, 246, ${(0.06 + 0.5 * t).toFixed(2)})`;
                  }
                  return (
                    <td
                      key={m}
                      className="border-b px-2 py-1.5 text-right tabular-nums"
                      style={bg ? { backgroundColor: bg } : undefined}
                      title={typeof v === 'number' ? String(v) : undefined}
                    >
                      {fmt(v, m)}
                    </td>
                  );
                })}
              </tr>
            ))}
            {visible.length === 0 && (
              <tr>
                <td colSpan={columns.length + 5} className="px-2 py-6 text-center text-muted-foreground">
                  No combinations match the current filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-muted-foreground">
        Darker blue is better. Columns marked ↓ are better when lower. Click a header to sort; click a combo name for its
        task details. Missing values (–) mean the evaluator did not run or was skipped for that combination.
      </p>
    </div>
  );
}
