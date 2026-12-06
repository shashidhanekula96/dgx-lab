import { Fragment, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { getExperiments, trainActive, type Experiment, type TrainSummary } from '../api'
import { StatusDot } from '../components/StatusDot'
import { usePoll } from '../hooks/usePoll'
import { useTraining, trainPercent } from '../hooks/useTraining'
import { formatDuration, formatMetric, formatStamp } from '../lib/format'
import { errorMessage } from '../lib/terms'
import { Bar } from './train/parts'
import { STATE_LABEL, stateTone } from './train/trainState'
import { METHOD_LABEL } from './train/fields'
import { bestRun } from './train/trainFormat'
import './train/train.css'

const MAX_COMPARE = 6

type Item = { kind: 'run'; run: TrainSummary; at: string } | { kind: 'experiment'; experiment: Experiment; runs: TrainSummary[]; at: string }

const bestText = (run: TrainSummary | null) =>
  run?.best ? `loss ${formatMetric(run.best.val_loss)}${run.best.val_score != null ? ` · score ${formatMetric(run.best.val_score)}` : ''}` : '—'

function RunRow({ run, child, picked, canPick, onPick }: { run: TrainSummary; child?: boolean; picked: boolean; canPick: boolean; onPick: (on: boolean) => void }) {
  return (
    <tr className={child ? 'train-child' : undefined}>
      <td>
        <input type="checkbox" aria-label={`Select ${run.name} to compare`} checked={picked} disabled={!picked && !canPick} onChange={(event) => onPick(event.target.checked)} />
      </td>
      <td>
        <Link className="id" to={`/train/${run.id}`}>{run.name}</Link>
        {child && run.variant ? <small className="muted train-variant">{run.variant}</small> : null}
      </td>
      <td>{run.base_model}</td>
      <td>{run.dataset_id}</td>
      <td><span className="train-nowrap">{METHOD_LABEL[run.method] ?? run.method}</span></td>
      <td><StatusDot tone={stateTone(run.state)} label={STATE_LABEL[run.state]} title={run.error ?? undefined} /></td>
      <td>
        <div className="train-progress-cell">
          <Bar value={run.step} max={run.total_steps} label={`${trainPercent(run)}% done`} />
          <span className="muted">{run.total_steps ? `${run.step.toLocaleString()} / ${run.total_steps.toLocaleString()} steps` : 'Not started'}</span>
        </div>
      </td>
      <td>{bestText(run)}</td>
      <td><span className="train-nowrap">{formatDuration(run.seconds)}</span></td>
      <td><span className="train-nowrap">{formatStamp(run.created_at)}</span></td>
    </tr>
  )
}

function ExperimentRow({ experiment, runs, open, onToggle }: { experiment: Experiment; runs: TrainSummary[]; open: boolean; onToggle: () => void }) {
  const total = experiment.variants.length
  const done = runs.filter((run) => !trainActive(run.state)).length
  const best = bestRun(runs)
  const seconds = runs.reduce((sum, run) => sum + (run.seconds ?? 0), 0)
  return (
    <tr className="train-experiment">
      <td />
      <td>
        <button type="button" className="train-caret" aria-expanded={open} aria-label={`${open ? 'Hide' : 'Show'} the runs of ${experiment.name}`} onClick={onToggle}>{open ? '▾' : '▸'}</button>
        <Link className="id" to={`/train/experiments/${experiment.id}`}>{experiment.name}</Link>
        <small className="muted train-variant">Experiment · {total} runs</small>
      </td>
      <td>{experiment.base_config.base_model}</td>
      <td>{experiment.base_config.dataset_id}</td>
      <td><span className="train-nowrap">{METHOD_LABEL[experiment.base_config.method] ?? experiment.base_config.method}</span></td>
      <td><StatusDot tone={stateTone(experiment.state)} label={STATE_LABEL[experiment.state]} /></td>
      <td>
        <div className="train-progress-cell">
          <Bar value={done} max={total} label={`${done} of ${total} done`} />
          <span className="muted">{done} of {total} done</span>
        </div>
      </td>
      <td>{bestText(best)}</td>
      <td><span className="train-nowrap">{formatDuration(seconds)}</span></td>
      <td><span className="train-nowrap">{formatStamp(experiment.created_at)}</span></td>
    </tr>
  )
}

export function TrainPage() {
  const navigate = useNavigate()
  const { runs, loaded, error } = useTraining()
  const experiments = usePoll(getExperiments, 3000)
  const [search, setSearch] = useState('')
  const [showTests, setShowTests] = useState(false)
  const [open, setOpen] = useState<string[]>([])
  const [picked, setPicked] = useState<string[]>([])

  const items = useMemo<Item[]>(() => {
    const known = new Map((experiments.data ?? []).map((item) => [item.id, item]))
    const visible = runs.filter((run) => showTests || run.mode !== 'lr_find')
    const q = search.trim().toLowerCase()
    const match = (text: string) => !q || text.toLowerCase().includes(q)
    const grouped = new Map<string, TrainSummary[]>()
    const out: Item[] = []
    for (const run of visible) {
      if (run.experiment_id && known.has(run.experiment_id)) grouped.set(run.experiment_id, [...(grouped.get(run.experiment_id) ?? []), run])
      else if (match(`${run.name} ${run.base_model} ${run.dataset_id}`)) out.push({ kind: 'run', run, at: run.created_at })
    }
    for (const [id, children] of grouped) {
      const experiment = known.get(id) as Experiment
      if (match(`${experiment.name} ${children.map((run) => run.name).join(' ')}`)) out.push({ kind: 'experiment', experiment, runs: children, at: experiment.created_at })
    }
    return out.sort((a, b) => b.at.localeCompare(a.at))
  }, [runs, experiments.data, search, showTests])

  const hasTests = runs.some((run) => run.mode === 'lr_find')
  const toggle = (id: string, list: string[], set: (next: string[]) => void) => set(list.includes(id) ? list.filter((item) => item !== id) : [...list, id])
  const canPick = picked.length < MAX_COMPARE

  return (
    <div className="train-page">
      <header className="page-head">
        <div>
          <h1>Train</h1>
        </div>
        <Link className="btn solid" to="/train/new">New training run</Link>
      </header>
      {error && !loaded ? <div className="banner">{errorMessage(error)}</div> : null}
      {!loaded && !error ? <p className="muted">Loading…</p> : null}
      {loaded ? (
        <>
          <div className="toolbar train-list-tools">
            {runs.length > 8 ? <input className="search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search" /> : null}
            <button type="button" className="btn" disabled={picked.length < 2} onClick={() => navigate(`/train/compare?ids=${picked.join(',')}`)}>
              Compare runs{picked.length ? ` (${picked.length})` : ''}
            </button>
            <span className="muted">{picked.length < 2 ? 'Tick 2 to 6 runs to compare them.' : picked.length >= MAX_COMPARE ? 'That is the most you can compare (6).' : ''}</span>
            {hasTests ? (
              <label className="train-switch">
                <input type="checkbox" checked={showTests} onChange={(event) => setShowTests(event.target.checked)} />
                <span>Show learning rate tests</span>
              </label>
            ) : null}
          </div>
          <div className="panel table-scroll">
            {items.length === 0 ? (
              <div className="train-empty">
                <p>Training teaches a model your task: it learns from the rows of a dataset, then you check whether it beats the model it started from.</p>
                <Link className="btn solid" to="/train/new">New training run</Link>
              </div>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th><span className="train-sr">Compare</span></th>
                    {['Name', 'Base model', 'Dataset', 'Method', 'State', 'Progress', 'Best validation', 'Time', 'When'].map((label) => (
                      <th key={label}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) =>
                    item.kind === 'run' ? (
                      <RunRow key={item.run.id} run={item.run} picked={picked.includes(item.run.id)} canPick={canPick} onPick={() => toggle(item.run.id, picked, setPicked)} />
                    ) : (
                      <Fragment key={item.experiment.id}>
                        <ExperimentRow experiment={item.experiment} runs={item.runs} open={open.includes(item.experiment.id)} onToggle={() => toggle(item.experiment.id, open, setOpen)} />
                        {open.includes(item.experiment.id)
                          ? item.runs.map((run) => <RunRow key={run.id} run={run} child picked={picked.includes(run.id)} canPick={canPick} onPick={() => toggle(run.id, picked, setPicked)} />)
                          : null}
                      </Fragment>
                    ),
                  )}
                </tbody>
              </table>
            )}
          </div>
        </>
      ) : null}
    </div>
  )
}
