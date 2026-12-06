import { useMemo, useState } from 'react'
import type { ArenaLeaderRow } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { RulesBadge } from './RulesBadge'
import { decisionMs, levelOf, percent, rulesLabel } from './util'

const variantKey = (row: ArenaLeaderRow) => (row.rules_edited && row.rules_sha ? row.rules_sha : 'default')

export function LeaderboardSection({ rows, nameOf }: { rows: ArenaLeaderRow[]; nameOf: (id: string) => string }) {
  const [model, setModel] = useState('')
  const [variant, setVariant] = useState('')
  const models = useMemo(() => [...new Set(rows.map((row) => row.model_id))], [rows])
  const variants = useMemo(() => {
    const seen = new Map<string, string>()
    for (const row of rows) seen.set(variantKey(row), rulesLabel(row.rules_sha, row.rules_edited))
    return [...seen.entries()]
  }, [rows])
  const visible = rows.filter((row) => (!model || row.model_id === model) && (!variant || variantKey(row) === variant))

  return (
    <section className="section arena-leaders">
      <div className="arena-leaders-head">
        <h2>Leaderboard</h2>
        <div className="arena-filters">
          <label className="field">
            Model
            <select data-testid="arena-leader-model" value={model} onChange={(event) => setModel(event.target.value)}>
              <option value="">All models</option>
              {models.map((id) => <option key={id} value={id}>{nameOf(id)}</option>)}
            </select>
          </label>
          <label className="field">
            Rules
            <select data-testid="arena-leader-rules" value={variant} onChange={(event) => setVariant(event.target.value)}>
              <option value="">All rules</option>
              {variants.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </select>
          </label>
        </div>
      </div>
      <div data-testid="arena-leaderboard" className="arena-history">
        <SortableTable<ArenaLeaderRow>
          rows={visible}
          rowKey={(row) => `${row.model_id}:${row.rules_sha ?? 'none'}`}
          empty={<p className="muted">{rows.length ? 'No rows match these filters.' : 'No matches yet.'}</p>}
          columns={[
            { key: 'model', label: 'Model', sortValue: (row) => nameOf(row.model_id), render: (row) => nameOf(row.model_id) },
            { key: 'rules', label: 'Rules', sortValue: (row) => variantKey(row), render: (row) => <RulesBadge sha={row.rules_sha} edited={row.rules_edited} scripted={row.interface === 'control'} /> },
            {
              key: 'settings',
              label: 'Settings',
              sortValue: (row) => row.settings_labels?.join(', ') ?? '',
              render: (row) => <span className="arena-settings-cell" title={row.settings_labels?.join('\n')}>{row.settings_labels?.length ? row.settings_labels.join(' / ') : '—'}</span>,
            },
            { key: 'matches', label: 'Matches', sortValue: (row) => row.matches, render: (row) => row.matches },
            { key: 'mean', label: 'Mean score', sortValue: (row) => row.mean_score, render: (row) => row.mean_score.toFixed(1) },
            { key: 'best', label: 'Best', sortValue: (row) => row.best_score, render: (row) => row.best_score },
            { key: 'level', label: 'Best level', sortValue: (row) => row.best_level, render: (row) => row.best_level ?? levelOf(row.best_score) },
            { key: 'survival', label: 'Survival', sortValue: (row) => row.mean_survival_steps ?? row.mean_steps, render: (row) => `${Math.round(row.mean_survival_steps ?? row.mean_steps)} moves` },
            { key: 'latency', label: 'Per move', sortValue: (row) => row.mean_decision_latency_ms ?? row.p50_decision_latency_ms, render: (row) => decisionMs(row.mean_decision_latency_ms ?? row.p50_decision_latency_ms) },
            { key: 'invalid', label: 'Invalid', sortValue: (row) => row.invalid_move_rate ?? row.unparsable_rate, render: (row) => percent(row.invalid_move_rate ?? row.unparsable_rate) },
          ]}
        />
      </div>
    </section>
  )
}
