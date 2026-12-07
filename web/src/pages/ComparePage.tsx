import { useCallback, useEffect, useMemo, useState, type CSSProperties } from 'react'
import { Link } from 'react-router-dom'
import {
  getLibraries,
  getMatrix,
  getRequirements,
  matrixExportUrl,
  type KpiMatrix,
  type LibraryPack,
  type MatrixCell,
  type MatrixQuery,
  type RequirementsProfile,
} from '../api'
import { formatMetric, formatMs, formatRows, formatScore } from '../lib/format'
import { ROW_OPTIONS, SPLIT_HINT, SPLITS, errorMessage, rowsParam } from '../lib/terms'
import { CompareNav } from './compare/CompareNav'
import { runHref } from './compare/links'
import { Requirements } from './compare/Requirements'
import './compare.css'

type MetricKey = 'primary_value' | 'p95_latency_ms' | 'tokens_per_second' | 'j_per_1k_tokens' | 'peak_mem_gb' | 'kpi_ok'

const METRICS: { key: MetricKey; label: string; better: 'high' | 'low' | 'flag' }[] = [
  { key: 'primary_value', label: 'Score', better: 'high' },
  { key: 'p95_latency_ms', label: 'p95 latency', better: 'low' },
  { key: 'tokens_per_second', label: 'Tokens/sec', better: 'high' },
  { key: 'j_per_1k_tokens', label: 'Energy per 1k tokens', better: 'low' },
  { key: 'peak_mem_gb', label: 'Peak memory GB', better: 'low' },
  { key: 'kpi_ok', label: 'Targets met', better: 'flag' },
]

function variantTitle(cell: MatrixCell): string {
  const line = (label: string | null | undefined, value: number) => `${label || 'default settings'}: ${formatMetric(value)}`
  const rest = cell.variants.map((v) => line(v.settings_label ?? v.prompt_id, v.primary_value))
  return [`${line(cell.settings_label, cell.primary_value)} (shown)`, ...rest].join('\n')
}

function cellText(key: MetricKey, cell: MatrixCell): string {
  const v = cell[key]
  if (key === 'kpi_ok') return v === true ? '✓' : v === false ? '✕' : '?'
  if (typeof v !== 'number') return '?'
  if (key === 'p95_latency_ms') return formatMs(v)
  if (key === 'primary_value') return formatMetric(v)
  return formatMetric(v, v >= 100 ? 0 : 1)
}

function shade(value: unknown, range: [number, number], better: 'high' | 'low' | 'flag'): CSSProperties | undefined {
  if (better === 'flag' || typeof value !== 'number') return undefined
  const [lo, hi] = range
  const t = hi === lo ? 0.5 : (value - lo) / (hi - lo)
  const strength = better === 'high' ? t : 1 - t
  return { '--heat': `${Math.round(8 + strength * 42)}%` } as CSSProperties
}

function Filters({ query, libraries, metric, onQuery, onMetric }: {
  query: MatrixQuery
  libraries: LibraryPack[]
  metric: MetricKey
  onQuery: (q: MatrixQuery) => void
  onMetric: (m: MetricKey) => void
}) {
  return (
    <section className="cmp-filters">
      <label className="field" title={SPLIT_HINT}>
        Split
        <select value={query.split} onChange={(e) => onQuery({ ...query, split: e.target.value })}>
          {SPLITS.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
      </label>
      <label className="field">
        Rows
        <select value={query.rowLimit} onChange={(e) => onQuery({ ...query, rowLimit: e.target.value })}>
          <option value="">Any</option>
          {ROW_OPTIONS.map((r) => <option key={rowsParam(r)} value={rowsParam(r)}>{formatRows(r)}</option>)}
        </select>
      </label>
      <label className="field">
        Scorer
        <select value={query.libraryId} onChange={(e) => onQuery({ ...query, libraryId: e.target.value })}>
          <option value="">Any</option>
          {libraries.map((l) => <option key={l.id} value={l.id}>{l.name}</option>)}
        </select>
      </label>
      <label className="field">
        Metric
        <select value={metric} onChange={(e) => onMetric(e.target.value as MetricKey)}>
          {METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
        </select>
      </label>
      <a className="btn cmp-export" href={matrixExportUrl(query, 'csv')}>Export CSV</a>
    </section>
  )
}

function Heatmap({ matrix, metric, query }: { matrix: KpiMatrix; metric: MetricKey; query: MatrixQuery }) {
  const spec = METRICS.find((m) => m.key === metric) ?? METRICS[0]
  const models = matrix.models.filter((m) => matrix.cells[m.id])
  const range = useMemo<[number, number]>(() => {
    const values = matrix.models
      .filter((m) => !m.reference)
      .flatMap((m) => Object.values(matrix.cells[m.id] ?? {}).map((cell) => cell[metric]))
      .filter((v): v is number => typeof v === 'number')
    return values.length ? [Math.min(...values), Math.max(...values)] : [0, 1]
  }, [matrix, metric])

  if (models.length === 0) return <div className="panel"><p className="muted">No runs for these filters.</p></div>
  return (
    <>
      {spec.better !== 'flag' ? (
        <div className="cmp-legend" title="Perfect-answer and baseline rows are left out of the colour range">
          <span>{spec.better === 'high' ? 'Lower' : 'Higher'}</span>
          <span className="cmp-ramp" />
          <span>{spec.better === 'high' ? 'Higher' : 'Lower'}</span>
          <span className="muted">Darker cells are better on this metric.</span>
        </div>
      ) : null}
      <div className="panel cmp-scroll">
        <table className="cmp-matrix">
          <thead>
            <tr>
              <th>Model</th>
              {matrix.datasets.map((d) => (
                <th key={d.id} title={d.name} className={d.empty ? 'cmp-empty-col' : ''}>{d.id}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id} className={m.reference ? 'cmp-ref' : undefined}>
                <td className="cmp-model">{m.name}</td>
                {matrix.datasets.map((d) => {
                  const cell = matrix.cells[m.id]?.[d.id]
                  if (!cell) {
                    return (
                      <td key={d.id} className="cmp-cell cmp-none">
                        {m.reference ? '—' : <Link className="cmp-run" to={runHref([m.id], [d.id], query.split, query.rowLimit)}>Run</Link>}
                      </td>
                    )
                  }
                  const tone = spec.better === 'flag' ? (cell.kpi_ok === true ? 'ok' : cell.kpi_ok === false ? 'fail' : '') : ''
                  return (
                    <td key={d.id} className={`cmp-cell ${tone}`} style={m.reference ? undefined : shade(cell[metric], range, spec.better)}>
                      <Link to={`/runs/${cell.run_id}`} title={formatScore(cell.primary, cell.primary_value)}>
                        {cellText(metric, cell)}
                      </Link>
                      {cell.variants.length > 0 && (
                        <span className="cmp-badge" title={variantTitle(cell)}>+{cell.variants.length}</span>
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function Tiles({ matrix }: { matrix: KpiMatrix }) {
  const real = matrix.models.filter((m) => !m.reference && matrix.cells[m.id])
  const active = matrix.datasets.filter((d) => !d.empty)
  const filled = real.reduce((n, m) => n + Object.keys(matrix.cells[m.id]).length, 0)
  const best = real
    .flatMap((m) => Object.entries(matrix.cells[m.id]).map(([dataset, cell]) => ({ model: m.name, dataset, cell })))
    .reduce<{ model: string; dataset: string; cell: MatrixCell } | null>(
      (top, item) => (!top || item.cell.primary_value > top.cell.primary_value ? item : top),
      null,
    )
  return (
    <section className="cmp-tiles">
      <div className="metric">
        <div className="k">Runs filled</div>
        <div className="v">{filled}<span className="cmp-of"> / {real.length * active.length}</span></div>
        <div className="s">{real.length} models × {active.length} datasets</div>
      </div>
      <div className="metric">
        <div className="k">Best score</div>
        <div className="v">{best ? formatMetric(best.cell.primary_value) : '—'}</div>
        <div className="s">{best ? `${best.model} on ${best.dataset}` : 'No runs yet'}</div>
      </div>
    </section>
  )
}

export function ComparePage() {
  const [query, setQuery] = useState<MatrixQuery>({ split: 'gold', rowLimit: '', libraryId: '' })
  const [libraries, setLibraries] = useState<LibraryPack[]>([])
  const [matrix, setMatrix] = useState<KpiMatrix | null>(null)
  const [metric, setMetric] = useState<MetricKey>('primary_value')
  const [profiles, setProfiles] = useState<RequirementsProfile[]>([])
  const [error, setError] = useState<string | null>(null)

  const loadProfiles = useCallback(async () => {
    setProfiles((await getRequirements()).profiles)
  }, [])

  useEffect(() => {
    getLibraries().then((d) => setLibraries(d.libraries)).catch((err) => setError(errorMessage(err)))
    getRequirements().then((d) => setProfiles(d.profiles)).catch((err) => setError(errorMessage(err)))
  }, [])

  useEffect(() => {
    let current = true
    getMatrix(query)
      .then((m) => {
        if (!current) return
        setMatrix(m)
        setError(null)
      })
      .catch((err) => {
        if (current) setError(errorMessage(err))
      })
    return () => {
      current = false
    }
  }, [query])

  const modelName = (id: string) => matrix?.models.find((m) => m.id === id)?.name ?? id

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Leaderboard</h1>
          <p>Every model on every dataset: each cell is the newest comparable run. Empty cells link to a quick run that fills them.</p>
        </div>
      </header>
      <CompareNav />
      {error && <div className="banner">{error}</div>}
      <Filters query={query} libraries={libraries} metric={metric} onQuery={setQuery} onMetric={setMetric} />
      {matrix ? <Tiles matrix={matrix} /> : null}
      <section className="section">
        {matrix ? <Heatmap matrix={matrix} metric={metric} query={query} /> : <p className="muted">Loading…</p>}
      </section>
      <Requirements
        matrix={matrix}
        query={query}
        saved={profiles}
        onSaved={loadProfiles}
        onPick={(p) => setQuery((q) => ({ ...q, split: p.split, rowLimit: p.row_limit === 'any' ? '' : String(p.row_limit) }))}
        modelName={modelName}
      />
    </>
  )
}
