import { useCallback, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { cancelEvalSuite, getEvalSuite, rejudgeRun, type EvalSuite, type SuiteCell } from '../../api'
import { StatusDot } from '../../components/StatusDot'
import { Term } from '../../components/Term'
import { usePoll } from '../../hooks/usePoll'
import { formatStamp } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { statusLabel, statusTone } from '../../lib/tone'
import { METRICS, PHASES, SLICE_LABEL, SLICE_NAMES, metricLabel, pct, suiteStatus } from './meta'
import './evals.css'

function PhaseStrip({ suite }: { suite: EvalSuite }) {
  const judged = Boolean(suite.config.judge_model)
  const phases = PHASES.filter((phase) => judged || phase.id !== 'judging')
  const current = suite.status === 'running' ? suite.progress.phase : 'complete'
  const at = phases.findIndex((phase) => phase.id === current)
  const { progress } = suite
  return (
    <ol className="evals-phases" aria-label="Suite progress">
      {phases.map((phase, index) => {
        const state = index < at || (suite.status === 'succeeded' && phase.id === 'complete') ? 'done' : index === at ? 'on' : ''
        return (
          <li key={phase.id} className={state} aria-current={state === 'on' ? 'step' : undefined}>
            <b>{index + 1}</b>
            <span>
              {phase.label}
              {state === 'on' && phase.id !== 'complete' ? ` · ${progress.done}/${progress.total}` : ''}
            </span>
          </li>
        )
      })}
    </ol>
  )
}

function Activity({ suite }: { suite: EvalSuite }) {
  if (suite.status !== 'running') return null
  const { progress } = suite
  const text = progress.serving
    ? `Loading ${progress.serving} on the model server…`
    : progress.phase === 'judging'
      ? `Judging ${progress.model_id ?? ''} on ${progress.dataset_id ?? ''} with ${suite.config.judge_model}`
      : progress.model_id
        ? `${progress.model_id} is answering ${progress.dataset_id}`
        : 'Starting…'
  return (
    <p className="evals-activity" role="status">
      <i aria-hidden="true" /> {text}
    </p>
  )
}

/** Value cell: a bar under the number, the column's best marked in text as well as colour. */
function Score({ value, best }: { value: number | undefined; best: boolean }) {
  if (value == null) return <span className="muted">—</span>
  return (
    <span className={`evals-score ${best ? 'best' : ''}`}>
      <span className="mono">{pct(value)}</span>
      {best ? <span className="evals-best">best</span> : null}
      <span className="evals-bar" aria-hidden="true"><i style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} /></span>
    </span>
  )
}

function Matrix({ suite, columns, onJudge, judging }: { suite: EvalSuite; columns: string[]; onJudge: (cell: SuiteCell) => void; judging: string | null }) {
  const multiData = suite.config.dataset_ids.length > 1
  const best = useMemo(() => {
    const out: Record<string, number> = {}
    for (const key of columns) {
      const values = suite.runs.map((cell) => cell.metrics?.[key]).filter((value): value is number => value != null)
      // A tie across every model marks nothing: "best" should point at a difference.
      if (values.length > 1 && Math.max(...values) > Math.min(...values)) out[key] = Math.max(...values)
    }
    return out
  }, [suite.runs, columns])
  return (
    <div className="table-scroll">
      <table className="evals-matrix" data-testid="suite-matrix">
        <thead>
          <tr>
            <th scope="col">Model</th>
            {multiData ? <th scope="col">Dataset</th> : null}
            {columns.map((key) => (
              <th key={key} scope="col">
                {METRICS[key]?.term ? <Term id={METRICS[key].term!}>{metricLabel(key)}</Term> : metricLabel(key)}
              </th>
            ))}
            <th scope="col">Result</th>
            <th scope="col"><span className="sr-only">Run</span></th>
          </tr>
        </thead>
        <tbody>
          {suite.runs.map((cell) => (
            <tr key={`${cell.model_id}-${cell.dataset_id}`}>
              <th scope="row">{cell.model_id}</th>
              {multiData ? <td>{cell.dataset_id}</td> : null}
              {columns.map((key) => (
                <td key={key}>
                  <Score value={cell.metrics?.[key]} best={best[key] != null && cell.metrics?.[key] === best[key]} />
                </td>
              ))}
              <td>
                <StatusDot
                  tone={cell.status === 'passed' ? 'ok' : cell.status === 'running' || cell.status === 'judging' || cell.status === 'queued' ? 'info' : statusTone(cell.status)}
                  label={cell.status === 'passed' ? 'met every target' : statusLabel(cell.status)}
                  title={cell.error ?? undefined}
                />
                {cell.error ? <small className="evals-cell-error">{cell.error}</small> : null}
              </td>
              <td className="evals-row-actions">
                {cell.status === 'awaiting_judge' && cell.run_id && suite.status !== 'running' && suite.config.judge_model ? (
                  <button type="button" className="btn" disabled={judging != null} onClick={() => onJudge(cell)}>
                    {judging === cell.run_id ? 'Judging…' : 'Judge now'}
                  </button>
                ) : null}
                {cell.run_id ? <Link to={`/runs/${cell.run_id}`}>Open run →</Link> : null}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** One row per model, ranked by its mean headline score over the benchmark's datasets. */
function Ranking({ suite }: { suite: EvalSuite }) {
  const rows = useMemo(() => {
    const byModel = new Map<string, { values: number[]; primary: string | null }>()
    for (const cell of suite.runs) {
      const entry = byModel.get(cell.model_id) ?? { values: [], primary: cell.primary ?? null }
      if (cell.primary_value != null) entry.values.push(cell.primary_value)
      byModel.set(cell.model_id, entry)
    }
    return [...byModel.entries()]
      .map(([model, entry]) => ({
        model,
        primary: entry.primary,
        scored: entry.values.length,
        mean: entry.values.length ? entry.values.reduce((a, b) => a + b, 0) / entry.values.length : null,
      }))
      .sort((a, b) => (b.mean ?? -1) - (a.mean ?? -1))
  }, [suite.runs])
  const datasets = suite.config.dataset_ids.length
  if (rows.length < 2) return null
  const top = rows[0]?.mean ?? null
  return (
    <section className="section" aria-labelledby="ranking-h">
      <h2 id="ranking-h">Leaderboard</h2>
      <div className="table-scroll">
        <table className="evals-matrix" data-testid="suite-ranking">
          <thead>
            <tr>
              <th scope="col">#</th>
              <th scope="col">Model</th>
              <th scope="col">{datasets > 1 ? 'Mean score' : 'Score'}{rows[0]?.primary ? ` (${metricLabel(rows[0].primary).toLowerCase()})` : ''}</th>
              {datasets > 1 ? <th scope="col">Datasets scored</th> : null}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={row.model}>
                <td className="mono">{row.mean == null ? '—' : index + 1}</td>
                <th scope="row">{row.model}</th>
                <td><Score value={row.mean ?? undefined} best={row.mean != null && row.mean === top && rows.length > 1} /></td>
                {datasets > 1 ? <td className="mono">{row.scored}/{datasets}</td> : null}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

/** Rows are groups (domain, request type, criterion); columns are models. Colour and number together. */
function Breakdown({ title, rows, models }: { title: string; rows: string[]; models: Array<{ id: string; values: Record<string, number> }> }) {
  if (!rows.length) return null
  return (
    <section className="section">
      <h2>{title}</h2>
      <div className="table-scroll">
        <table className="evals-heat">
          <thead>
            <tr>
              <th scope="col">{title.replace(/^By /, '').replace(/^./, (c) => c.toUpperCase())}</th>
              {models.map((model) => <th key={model.id} scope="col">{model.id}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row}>
                <th scope="row">{SLICE_NAMES[row] ?? row}</th>
                {models.map((model) => {
                  const value = model.values[row]
                  return (
                    <td key={model.id} style={value == null ? undefined : { ['--heat' as string]: String(value) }} className={value == null ? 'empty' : ''}>
                      {pct(value)}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export function SuitePage() {
  const { suiteId = '' } = useParams()
  const load = useCallback(() => getEvalSuite(suiteId), [suiteId])
  const { data: suite, error, refresh } = usePoll(load, 2000)
  const [actionError, setActionError] = useState('')
  const [judging, setJudging] = useState<string | null>(null)

  if (!suite) {
    return (
      <div className="evals-page">
        <Link className="back-link" to="/benchmark">← Benchmarks</Link>
        {error ? <div className="banner">{errorMessage(error)}</div> : <p className="muted">Loading…</p>}
      </div>
    )
  }

  const columns = Object.keys(METRICS).filter((key) => suite.runs.some((cell) => cell.metrics?.[key] != null))
  const status = suiteStatus(suite)
  const sliceRows = [...new Set(suite.runs.flatMap((cell) => (cell.by_slice ?? []).map((item) => item.name)))].sort()
  const sliceModels = suite.runs.map((cell) => ({
    id: suite.config.dataset_ids.length > 1 ? `${cell.model_id} · ${cell.dataset_id}` : cell.model_id,
    values: Object.fromEntries((cell.by_slice ?? []).map((item) => [item.name, item.value])),
  }))
  const criteriaRows = [...new Set(suite.runs.flatMap((cell) => Object.keys(cell.criteria ?? {})))].sort()
  const criteriaModels = suite.runs.map((cell) => ({
    id: suite.config.dataset_ids.length > 1 ? `${cell.model_id} · ${cell.dataset_id}` : cell.model_id,
    values: cell.criteria ?? {},
  }))
  const waiting = suite.runs.filter((cell) => cell.status === 'awaiting_judge').length

  async function stop() {
    setActionError('')
    try {
      await cancelEvalSuite(suite!.id)
      await refresh()
    } catch (err) {
      setActionError(errorMessage(err))
    }
  }

  async function judge(cell: SuiteCell) {
    if (!cell.run_id || !suite?.config.judge_model) return
    setActionError('')
    setJudging(cell.run_id)
    try {
      await rejudgeRun(cell.run_id, suite.config.judge_model)
    } catch (err) {
      setActionError(errorMessage(err))
    } finally {
      setJudging(null)
    }
  }

  return (
    <div className="evals-page">
      <Link className="back-link" to="/benchmark">← Benchmarks</Link>
      <header className="page-head">
        <div>
          <h1>{suite.name}</h1>
          <p className="muted">
            {suite.config.dataset_ids.join(', ')} · {suite.config.eval_split} split · {suite.config.limit ? `${suite.config.limit} rows` : 'every row'}
            {suite.config.judge_model ? ` · judged by ${suite.config.judge_model}` : ''} · started {formatStamp(suite.created_at)}
          </p>
        </div>
        <div className="head-actions">
          <StatusDot tone={status.tone} label={suite.status === 'running' ? 'running' : status.label} />
          {suite.status === 'running' ? <button type="button" className="btn danger" onClick={() => void stop()}>Stop</button> : null}
        </div>
      </header>
      {suite.error ? <div className="banner">{suite.error}</div> : null}
      {actionError ? <div className="banner">{actionError}</div> : null}
      {suite.warnings.map((warning) => <div key={warning} className="banner warn">{warning}</div>)}
      <PhaseStrip suite={suite} />
      <Activity suite={suite} />
      {waiting && suite.status !== 'running' ? (
        <div className="banner warn">
          {waiting} {waiting === 1 ? 'run has' : 'runs have'} answers but no judge scores yet. Use Judge now to score them with {suite.config.judge_model}.
        </div>
      ) : null}

      <Ranking suite={suite} />
      <section className="section">
        <h2>Every run</h2>
        <Matrix suite={suite} columns={columns} onJudge={(cell) => void judge(cell)} judging={judging} />
        <p className="muted evals-footnote">
          Scores are shares from 0 to 100%. Each row is an ordinary run: open it for the cases, gates, speed and the exact prompts sent.
        </p>
      </section>
      <Breakdown title={`By ${(SLICE_LABEL[suite.kind] ?? 'group').toLowerCase()}`} rows={sliceRows} models={sliceModels} />
      <Breakdown title="By criterion" rows={criteriaRows} models={criteriaModels} />
    </div>
  )
}
