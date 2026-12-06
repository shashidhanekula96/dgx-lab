import { useMemo, useState } from 'react'
import type { ArenaLog } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { formatStamp } from '../../lib/format'
import { RulesBadge } from './RulesBadge'
import { endLabel, levelOf } from './util'

export function HistoryPanel({
  matches,
  modelId,
  nameOf,
  replayId,
  busy,
  onReplay,
  onAgain,
}: {
  matches: ArenaLog[]
  modelId: string
  nameOf: (id: string) => string
  replayId: string | null
  busy: boolean
  onReplay: (row: ArenaLog) => void
  onAgain: (row: ArenaLog) => void
}) {
  const [onlyThis, setOnlyThis] = useState(false)
  const rows = useMemo(
    () => (onlyThis ? matches.filter((row) => row.model_id === modelId) : matches),
    [matches, modelId, onlyThis],
  )

  return (
    <div className="arena-panel-body" data-testid="session-log">
      <label className="arena-check">
        <input type="checkbox" checked={onlyThis} onChange={(event) => setOnlyThis(event.target.checked)} />
        Only {nameOf(modelId) || 'this model'}
      </label>
      <div className="arena-history">
        <SortableTable<ArenaLog>
          rows={rows}
          rowKey={(row) => row.match_id}
          rowClassName={(row) => (row.match_id === replayId ? 'arena-row-active' : '')}
          empty={<p className="muted">No matches yet. Play one to fill this list.</p>}
          columns={[
            {
              key: 'model',
              label: 'Model',
              sortValue: (row) => nameOf(row.model_id),
              render: (row) => (
                <span className="arena-history-model" title={`${formatStamp(row.ts)} · ${endLabel(row.end_reason)}${row.settings_label ? ` · ${row.settings_label}` : ''}`}>
                  {nameOf(row.model_id)}
                </span>
              ),
            },
            {
              key: 'score',
              label: 'Score',
              sortValue: (row) => row.score,
              render: (row) => <>{row.score} <span className="muted" title="Level reached">L{row.level ?? levelOf(row.score)}</span></>,
            },
            { key: 'moves', label: 'Moves', sortValue: (row) => row.steps, render: (row) => row.survival_steps ?? row.steps },
            {
              key: 'device',
              label: 'Device',
              sortValue: (row) => row.inference_device ?? '',
              render: (row) => (
                <span title={row.runtime_warning ?? undefined}>
                  {row.inference_device === 'cuda' ? 'GPU' : row.inference_device === 'cpu' ? 'CPU' : row.inference_device ?? '—'}
                  {row.runtime_warning ? ' · slow' : ''}
                </span>
              ),
            },
            { key: 'rules', label: 'Rules', sortValue: (row) => (row.rules_edited ? row.rules_sha ?? '' : ''), render: (row) => <RulesBadge sha={row.rules_sha} edited={row.rules_edited} scripted={row.interface === 'control'} /> },
            { key: 'seed', label: 'Seed', sortValue: (row) => row.seed, render: (row) => <span className="mono">{row.seed}</span> },
            {
              key: 'actions',
              label: '',
              render: (row) => (
                <span className="arena-row-actions">
                  <button className="btn" type="button" disabled={busy} onClick={() => onReplay(row)}>Replay</button>
                  <button className="btn" type="button" disabled={busy} title="Play this model again on the same seed" onClick={() => onAgain(row)}>Again</button>
                </span>
              ),
            },
          ]}
        />
      </div>
    </div>
  )
}
