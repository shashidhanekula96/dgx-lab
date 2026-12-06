import { Link } from 'react-router-dom'
import type { RunMetaWithSettings } from '../api'
import type { Column } from '../components/SortableTable'
import { formatRows, formatScore, formatStamp } from '../lib/format'
import { modeLabel, SPLIT_HINT } from '../lib/terms'
import { statusLabel, statusTone } from '../lib/tone'

/** The run table shared by Overview and Runs. */
export const runColumns: Column<RunMetaWithSettings>[] = [
  {
    key: 'when',
    label: 'When',
    sortValue: (run) => run.created_at ?? run.run_id,
    render: (run) => <Link className="run-nowrap" to={`/runs/${run.run_id}`}>{formatStamp(run.created_at)}</Link>,
  },
  { key: 'model', label: 'Model', sortValue: (run) => run.model_id, render: (run) => <span className="run-dataset-cell">{run.model_id ?? "—"}</span> },
  {
    key: 'dataset',
    label: 'Dataset · split',
    sortValue: (run) => `${run.dataset_id ?? ''} ${run.split ?? ''}`,
    render: (run) => (
      <span className="run-dataset-cell">
        {run.dataset_id ?? '—'} · <span title={run.split === 'gold' ? SPLIT_HINT : undefined}>{run.split ?? '—'}</span>
      </span>
    ),
  },
  { key: 'mode', label: 'Mode', sortValue: (run) => modeLabel(run.runner), render: (run) => modeLabel(run.runner) },
  {
    key: 'settings',
    label: 'Settings',
    sortValue: (run) => run.settings_label ?? '',
    render: (run) => (
      <span className="run-settings-cell" title={run.settings_label ?? undefined}>{run.settings_label || '—'}</span>
    ),
  },
  {
    key: 'score',
    label: 'Score',
    sortValue: (run) => run.primary_value,
    render: (run) => <span className="mono run-nowrap">{formatScore(run.primary, run.primary_value)}</span>,
  },
  {
    key: 'status',
    label: 'Status',
    sortValue: (run) => run.status,
    render: (run) => <span className={`pill ${statusTone(run.status)}`}>{statusLabel(run.status)}</span>,
  },
  {
    key: 'rows',
    label: 'Rows',
    sortValue: (run) => run.row_limit ?? Number.MAX_SAFE_INTEGER,
    render: (run) => <span className="mono">{formatRows(run.row_limit)}</span>,
  },
]
