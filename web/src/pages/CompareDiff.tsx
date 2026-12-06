import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { diffRuns, getRuns, type Disagreement, type RunDiff, type RunMeta, type RunSignificance } from '../api'
import { SortableTable } from '../components/SortableTable'
import { clip, promptBody, formatMetric, formatMs, formatRows, runLabel } from '../lib/format'
import { errorMessage, modeLabel } from '../lib/terms'
import { CompareNav } from './compare/CompareNav'
import { metricWords } from './compare/links'
import './compare.css'

/** Run fields that are bookkeeping, not results. */
const SKIP = new Set(['seed', 'row_limit', 'primary_value'])

type MetricRow = { key: string; left: number | null; right: number | null; delta: number | null }

const num = (value: unknown) => (typeof value === 'number' ? value : null)
const signed = (value: number | null, text: string) => (value != null && value > 0 ? `+${text}` : text)

function formatValue(key: string, value: number | null): string {
  return key.endsWith('_ms') ? formatMs(value) : formatMetric(value)
}

function runOption(run: RunMeta): string {
  const who = run.runner === 'oracle' || run.runner === 'baseline' ? modeLabel(run.runner) : run.model_id ?? '?'
  return `${runLabel(run.run_id)} · ${who} · ${run.dataset_id ?? '?'} · ${formatRows(run.row_limit)} rows`
}

function metricRows(diff: RunDiff): MetricRow[] {
  return Object.entries(diff.metrics_diff)
    .filter(([key, value]) => !SKIP.has(key) && (typeof value.left === 'number' || typeof value.right === 'number'))
    .map(([key, value]) => {
      const left = num(value.left)
      const right = num(value.right)
      return { key, left, right, delta: left != null && right != null ? right - left : null }
    })
}

function RunPicker({ label, value, runs, onChange }: { label: string; value: string; runs: RunMeta[]; onChange: (id: string) => void }) {
  return (
    <label className="field">
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Select a run</option>
        {runs.map((run) => <option key={run.run_id} value={run.run_id}>{runOption(run)}</option>)}
      </select>
    </label>
  )
}

/** Shown right − left, to match the metrics table. The API reports left − right. */
function Significance({ sig }: { sig: RunSignificance }) {
  const delta = sig.delta == null ? null : -sig.delta
  const low = sig.ci_high == null ? null : -sig.ci_high
  const high = sig.ci_low == null ? null : -sig.ci_low
  return (
    <p className={`banner ${sig.tie ? 'warn' : 'ok'}`}>
      {metricWords(sig.metric)} right − left {signed(delta, formatMetric(delta))} (95% CI {formatMetric(low)} to {formatMetric(high)},
      p {formatMetric(sig.p_value, 4)}, {sig.n_paired} paired rows). {sig.tie ? 'A tie: the interval includes 0.' : 'A real difference.'}
    </p>
  )
}

function DisagreementTable({ title, rows, total }: { title: string; rows: Disagreement[]; total: number }) {
  if (rows.length === 0) return null
  return (
    <section className="section">
      <h2>{title} · {rows.length < total ? `first ${rows.length} of ${total}` : total}</h2>
      <SortableTable<Disagreement>
        rows={rows}
        rowKey={(row) => row.id}
        columns={[
          { key: 'prompt', label: 'Prompt', sortValue: (row) => row.prompt, render: (row) => <span title={row.prompt}>{clip(promptBody(row.prompt), 90)}</span> },
          { key: 'gold', label: 'Gold', sortValue: (row) => row.reference, render: (row) => clip(row.reference, 40) },
          { key: 'left', label: 'Left', sortValue: (row) => row.left_prediction, render: (row) => clip(row.left_prediction, 40) },
          { key: 'right', label: 'Right', sortValue: (row) => row.right_prediction, render: (row) => clip(row.right_prediction, 40) },
        ]}
      />
    </section>
  )
}

function DiffView({ diff }: { diff: RunDiff }) {
  const paired = diff.comparable ? diff.paired : null
  return (
    <>
      {diff.comparable ? null : <div className="banner warn">Not comparable: {diff.compare_reason}.</div>}
      {diff.significance ? <Significance sig={diff.significance} /> : null}
      {paired ? (
        <p className="cmp-paired">
          Of {paired.shared} shared rows: only left correct <strong>{paired.win}</strong> · only right correct <strong>{paired.loss}</strong> · same <strong>{paired.tie}</strong>
        </p>
      ) : null}
      <SortableTable<MetricRow>
        rows={metricRows(diff)}
        rowKey={(row) => row.key}
        columns={[
          { key: 'metric', label: 'Metric', sortValue: (row) => row.key, render: (row) => metricWords(row.key) },
          { key: 'left', label: 'Left', sortValue: (row) => row.left, render: (row) => <span className="mono">{formatValue(row.key, row.left)}</span> },
          { key: 'right', label: 'Right', sortValue: (row) => row.right, render: (row) => <span className="mono">{formatValue(row.key, row.right)}</span> },
          {
            key: 'delta',
            label: 'Right − left',
            sortValue: (row) => row.delta,
            render: (row) => <span className="mono">{signed(row.delta, formatValue(row.key, row.delta))}</span>,
          },
        ]}
      />
      {paired ? (
        <>
          <DisagreementTable title="Only left correct" rows={paired.left_only} total={paired.win} />
          <DisagreementTable title="Only right correct" rows={paired.right_only} total={paired.loss} />
        </>
      ) : null}
    </>
  )
}

export function CompareDiff() {
  const [params, setParams] = useSearchParams()
  const left = params.get('left') ?? ''
  const right = params.get('right') ?? ''
  const pairKey = `${left}|${right}`
  const [runs, setRuns] = useState<RunMeta[]>([])
  const [loaded, setLoaded] = useState<{ key: string; diff: RunDiff | null; error: string | null } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    getRuns().then((res) => setRuns(res.runs.filter((run) => run.dataset_id))).catch((err) => setError(errorMessage(err)))
  }, [])

  useEffect(() => {
    if (!left || !right || left === right) return
    let stale = false
    diffRuns(left, right)
      .then((diff) => !stale && setLoaded({ key: pairKey, diff, error: null }))
      .catch((err) => !stale && setLoaded({ key: pairKey, diff: null, error: errorMessage(err) }))
    return () => {
      stale = true
    }
  }, [left, right, pairKey])

  function pick(side: 'left' | 'right', id: string) {
    const next = new URLSearchParams(params)
    if (id) next.set(side, id)
    else next.delete(side)
    setParams(next, { replace: true })
  }

  const current = loaded?.key === pairKey ? loaded : null
  return (
    <>
      <header className="page-head">
        <div>
          <h1>Leaderboard</h1>
          <p>Two runs side by side.</p>
        </div>
      </header>
      <CompareNav />
      {error || current?.error ? <div className="banner">{error ?? current?.error}</div> : null}
      <div className="form-row cmp-pickers">
        <RunPicker label="Left run" value={left} runs={runs} onChange={(id) => pick('left', id)} />
        <RunPicker label="Right run" value={right} runs={runs} onChange={(id) => pick('right', id)} />
      </div>
      {left && right && left === right ? <p className="muted">Pick two different runs.</p> : null}
      {current?.diff ? <DiffView diff={current.diff} /> : null}
    </>
  )
}
