// Requirements editor and the ranked recommendation, under the matrix.
import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  deleteRequirements,
  evaluateRequirements,
  saveRequirements,
  type Constraint,
  type Evaluation,
  type KpiMatrix,
  type MatrixQuery,
  type MissingRun,
  type RankedModel,
  type RequirementsProfile,
  type SignificanceEntry,
} from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { formatMetric } from '../../lib/format'
import { errorMessage, rowsParam } from '../../lib/terms'
import { metricWords, runHref } from './links'

const OPS: Array<{ op: Constraint['op']; label: string }> = [
  { op: '>=', label: 'at least' },
  { op: '<=', label: 'at most' },
  { op: '>', label: 'above' },
  { op: '<', label: 'below' },
]

const METRIC_LABELS: Record<string, string> = {
  primary_value: 'Score',
  p95_latency_ms: 'p95 latency (ms)',
  tokens_per_second: 'Tokens/sec',
  j_per_1k_tokens: 'Energy per 1k tokens (joules)',
  peak_mem_gb: 'Peak memory (GB)',
}

const MODEL_FIELDS: Record<string, string> = { params_b: 'Model parameters (B)', size_gb: 'Model size (GB)' }

const NEW = ''

/** One editable constraint. scope is "dataset:<id|*>", "task:<task>" or "model:<field>". */
type Row = { scope: string; metric: string; op: Constraint['op']; value: string }

const blank = (): Row => ({ scope: 'dataset:*', metric: 'primary_value', op: '>=', value: '0.8' })

function toRow(c: Constraint): Row {
  const scope = c.model !== undefined ? `model:${c.model}` : c.task !== undefined ? `task:${c.task}` : `dataset:${c.dataset ?? '*'}`
  return { scope, metric: c.metric ?? '', op: c.op, value: String(c.value) }
}

function fromRow(row: Row): Constraint {
  const [kind, target] = [row.scope.slice(0, row.scope.indexOf(':')), row.scope.slice(row.scope.indexOf(':') + 1)]
  const base = { op: row.op, value: Number(row.value) }
  if (kind === 'model') return { model: target, ...base }
  return { [kind]: target, metric: row.metric, ...base }
}

const slug = (name: string) => name.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')

function scopeOptions(matrix: KpiMatrix | null, current: string[]): Array<[string, string]> {
  const datasets = matrix?.datasets ?? []
  const tasks = [...new Set(datasets.map((d) => d.task).filter((t): t is string => Boolean(t)))]
  const options: Array<[string, string]> = [
    ['dataset:*', 'Every dataset'],
    ...datasets.map((d): [string, string] => [`dataset:${d.id}`, `Dataset ${d.name}`]),
    ...tasks.map((t): [string, string] => [`task:${t}`, `Task ${t}`]),
    ...Object.entries(MODEL_FIELDS).map(([key, label]): [string, string] => [`model:${key}`, label]),
  ]
  current.filter((value) => !options.some(([key]) => key === value)).forEach((value) => options.push([value, value]))
  return options
}

function metricOptions(matrix: KpiMatrix | null, current: string[]): string[] {
  const keys = new Set(Object.keys(METRIC_LABELS))
  Object.values(matrix?.cells ?? {}).forEach((per) =>
    Object.values(per).forEach((cell) => cell.primary && keys.add(cell.primary)),
  )
  current.forEach((metric) => metric && keys.add(metric))
  return [...keys]
}

function ConstraintRow({ row, scopes, metrics, onChange, onRemove }: {
  row: Row
  scopes: Array<[string, string]>
  metrics: string[]
  onChange: (patch: Partial<Row>) => void
  onRemove: () => void
}) {
  const modelField = row.scope.startsWith('model:')
  return (
    <div className="cmp-constraint">
      <select value={row.scope} aria-label="Applies to" onChange={(e) => onChange({ scope: e.target.value, metric: row.metric || 'primary_value' })}>
        {scopes.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
      {modelField ? null : (
        <select value={row.metric} aria-label="Metric" onChange={(e) => onChange({ metric: e.target.value })}>
          {metrics.map((m) => <option key={m} value={m}>{METRIC_LABELS[m] ?? metricWords(m)}</option>)}
        </select>
      )}
      <span className="muted">must be</span>
      <select value={row.op} aria-label="Comparison" onChange={(e) => onChange({ op: e.target.value as Constraint['op'] })}>
        {OPS.map((o) => <option key={o.op} value={o.op}>{o.label}</option>)}
      </select>
      <input type="number" step="any" value={row.value} aria-label="Value" onChange={(e) => onChange({ value: e.target.value })} />
      <button type="button" className="btn" onClick={onRemove}>Remove</button>
    </div>
  )
}

function missingHref(missing: MissingRun[], fallbackSplit: string, anyRows: boolean): string {
  const models = [...new Set(missing.map((m) => m.model_id))]
  const datasets = [...new Set(missing.map((m) => m.dataset_id))]
  const first = missing[0]
  // With "any" rows the profile has no row count to ask for; Run uses its own default.
  return runHref(models, datasets, first?.split ?? fallbackSplit, first && !anyRows ? rowsParam(first.limit) : '')
}

function RankedCard({ row, name, split, anyRows }: { row: RankedModel; name: string; split: string; anyRows: boolean }) {
  return (
    <article className={`cmp-rank panel ${row.meets_all ? 'pass' : 'fail'}`}>
      <header>
        <span className="cmp-pos">#{row.rank}</span>
        <strong>{name}</strong>
        <span className={`pill ${row.meets_all ? 'ok' : 'fail'}`}>{row.meets_all ? 'meets all' : 'misses some'}</span>
        <span className="muted cmp-score">score {formatMetric(row.score)} · coverage {Math.round(row.coverage * 100)}%</span>
      </header>
      {row.failures.length > 0 && (
        <ul className="cmp-reasons">
          {row.failures.map((f) => <li key={f}>{f}</li>)}
        </ul>
      )}
      {row.missing.length > 0 && (
        <div className="cmp-missing">
          <span className="muted">Missing: {row.missing.map((m) => m.dataset_id).join(', ')}</span>
          <Link className="btn" to={missingHref(row.missing, split, anyRows)}>Run missing</Link>
        </div>
      )}
    </article>
  )
}

function Recommendation({ evaluation, modelName, split }: { evaluation: Evaluation; modelName: (id: string) => string; split: string }) {
  const { ranked } = evaluation
  const top = ranked[0]
  const versus = top?.versus_next
  const missing = ranked.flatMap((row) => row.missing)
  const anyRows = evaluation.profile.row_limit === 'any'
  return (
    <section className="section">
      <h2>Recommendation</h2>
      {missing.length > 0 && (
        <div className="cmp-missing cmp-run-missing">
          <span className="muted">{missing.length} required run{missing.length === 1 ? ' is' : 's are'} missing.</span>
          <Link className="btn" to={missingHref(missing, split, anyRows)}>Run missing</Link>
        </div>
      )}
      {versus && (
        <p className={`banner ${versus.tie ? 'warn' : 'ok'}`}>
          {versus.tie
            ? `${modelName(top.model_id)} and ${modelName(versus.model_id)} are tied; prefer the cheaper one.`
            : `${modelName(top.model_id)} beats ${modelName(versus.model_id)} on at least one dataset.`}
        </p>
      )}
      <div className="cmp-ranked">
        {ranked.map((row) => <RankedCard key={row.model_id} row={row} name={modelName(row.model_id)} split={split} anyRows={anyRows} />)}
      </div>
      {versus && (
        <SortableTable<SignificanceEntry>
          rows={versus.entries}
          rowKey={(e) => e.dataset_id}
          columns={[
            { key: 'dataset', label: 'Dataset', sortValue: (e) => e.dataset_id, render: (e) => e.dataset_id },
            { key: 'delta', label: 'Difference (#1 − #2)', sortValue: (e) => e.delta, render: (e) => <span className="mono">{formatMetric(e.delta)}</span> },
            { key: 'ci', label: '95% CI', render: (e) => <span className="mono">{formatMetric(e.ci_low)} to {formatMetric(e.ci_high)}</span> },
            { key: 'p', label: 'p', sortValue: (e) => e.p_value, render: (e) => <span className="mono">{formatMetric(e.p_value, 4)}</span> },
            { key: 'n', label: 'Paired rows', sortValue: (e) => e.n_paired, render: (e) => <span className="mono">{e.n_paired}</span> },
            { key: 'verdict', label: 'Verdict', sortValue: (e) => e.tie, render: (e) => <span className={`pill ${e.tie ? 'warn' : 'ok'}`}>{e.tie ? 'tie' : 'differs'}</span> },
          ]}
        />
      )}
    </section>
  )
}

export function Requirements({ matrix, query, saved, onSaved, onPick, modelName }: {
  matrix: KpiMatrix | null
  query: MatrixQuery
  saved: RequirementsProfile[]
  onSaved: () => Promise<void>
  onPick: (profile: RequirementsProfile) => void
  modelName: (id: string) => string
}) {
  const [savedId, setSavedId] = useState(NEW)
  const [name, setName] = useState('')
  const [rows, setRows] = useState<Row[]>([blank()])
  const [weights, setWeights] = useState('')
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const scopes = scopeOptions(matrix, rows.map((r) => r.scope))
  const metrics = metricOptions(matrix, rows.map((r) => r.metric))
  const id = savedId || slug(name)
  const exists = saved.some((p) => p.id === savedId)

  function pick(nextId: string) {
    const found = saved.find((p) => p.id === nextId)
    setSavedId(found ? found.id : NEW)
    setName(found?.name ?? '')
    setRows(found ? found.constraints.map(toRow) : [blank()])
    setWeights(found ? Object.entries(found.weights).map(([k, v]) => `${k}=${v}`).join(', ') : '')
    setEvaluation(null)
    if (found) onPick(found)
  }

  function build(): RequirementsProfile {
    const parsed: Record<string, number> = {}
    weights.split(',').forEach((part) => {
      const [k, v] = part.split('=').map((s) => s.trim())
      if (k && Number(v) > 0) parsed[k] = Number(v)
    })
    return {
      id,
      name: name || id,
      split: query.split,
      row_limit: !query.rowLimit ? 'any' : query.rowLimit === 'all' ? 'all' : Number(query.rowLimit),
      constraints: rows.map(fromRow),
      weights: parsed,
    }
  }

  async function act(action: () => Promise<void>) {
    setBusy(true)
    setError(null)
    setNotice(null)
    try {
      await action()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const evaluate = () => act(async () => setEvaluation(await evaluateRequirements(build(), query)))
  const save = () =>
    act(async () => {
      const done = await saveRequirements(build(), exists)
      await onSaved()
      setSavedId(done.id)
      setNotice('Saved.')
    })
  const remove = () =>
    act(async () => {
      await deleteRequirements(savedId)
      await onSaved()
      pick(NEW)
      setNotice('Deleted.')
    })

  const update = (i: number, patch: Partial<Row>) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)))

  return (
    <>
      <section className="section">
        <h2>Requirements</h2>
        {error && <div className="banner">{error}</div>}
        <div className="panel cmp-req">
          <div className="cmp-req-head">
            <label className="field">
              Saved
              <select value={savedId} onChange={(e) => pick(e.target.value)}>
                <option value={NEW}>New</option>
                {saved.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
              </select>
            </label>
            <label className="field">
              Name
              <input value={name} placeholder="Name to save under" onChange={(e) => setName(e.target.value)} />
            </label>
            <label className="field cmp-weights" title="Make some datasets count more, e.g. support-intent=2, squad-v2=0.5. Datasets you do not list count once.">
              Dataset weights
              <input value={weights} placeholder="dataset=2, other=1" onChange={(e) => setWeights(e.target.value)} />
            </label>
          </div>
          {rows.map((r, i) => (
            <ConstraintRow
              key={i}
              row={r}
              scopes={scopes}
              metrics={metrics}
              onChange={(patch) => update(i, patch)}
              onRemove={() => setRows(rows.filter((_, j) => j !== i))}
            />
          ))}
          <div className="cmp-req-actions">
            <button type="button" className="btn" onClick={() => setRows([...rows, blank()])}>Add requirement</button>
            <button type="button" className="btn solid" disabled={busy || rows.length === 0} onClick={() => void evaluate()}>Evaluate</button>
            <button type="button" className="btn" disabled={busy || !id} onClick={() => void save()}>Save</button>
            {exists && <button type="button" className="btn danger" disabled={busy} onClick={() => void remove()}>Delete</button>}
            {notice && <span className="muted">{notice}</span>}
          </div>
        </div>
      </section>
      {evaluation && <Recommendation evaluation={evaluation} modelName={modelName} split={query.split} />}
    </>
  )
}
