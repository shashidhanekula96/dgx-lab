import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { cancelExperiment, getExperiment, trainActive, type Experiment, type TrainSummary } from '../../api'
import { StatusDot } from '../../components/StatusDot'
import { Term } from '../../components/Term'
import { usePoll } from '../../hooks/usePoll'
import { trainPercent } from '../../hooks/useTraining'
import { formatDuration, formatMetric } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { CurvePanel } from './CurveChart'
import { Bar } from './parts'
import { STATE_LABEL, stateTone } from './trainState'
import { bestRun } from './trainFormat'
import './train.css'

function Inner({ id }: { id: string }) {
  const { data, error, refresh } = usePoll<Experiment>(() => getExperiment(id), 2500)
  const [busy, setBusy] = useState(false)
  const [failure, setFailure] = useState<string | null>(null)

  if (!data) {
    return (
      <div className="train-page">
        <Link className="back-link" to="/train">← Train</Link>
        {error ? <div className="banner">{errorMessage(error)}</div> : <p className="muted">Loading…</p>}
      </div>
    )
  }
  const runs = data.runs ?? []
  const rows = data.variants.map((variant) => ({ variant, run: runs.find((item) => item.variant === variant.label) ?? null }))
  const done = rows.filter((row) => row.run && !trainActive(row.run.state)).length
  const live = trainActive(data.state)
  const finished = runs.filter((run) => run.best?.val_loss != null)
  const best = bestRun(finished)
  const ranked = [...finished].sort((a, b) => (a.best?.val_loss ?? 0) - (b.best?.val_loss ?? 0)).slice(0, 6)

  async function stop() {
    setBusy(true)
    setFailure(null)
    try {
      await cancelExperiment(id)
      await refresh()
    } catch (err) {
      setFailure(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const stateOf = (run: TrainSummary | null) => (run ? <StatusDot tone={stateTone(run.state)} label={STATE_LABEL[run.state]} /> : <span className="muted">{live ? 'Waiting' : 'Not run'}</span>)

  return (
    <div className="train-page train-run">
      <Link className="back-link" to="/train">← Train</Link>
      <header className="page-head">
        <div className="run-title">
          <h1>{data.name}</h1>
          <small className="muted">{done} of {data.variants.length} runs done · <Term id="experiment">What is an experiment?</Term></small>
        </div>
        <div className="head-actions">
          <StatusDot tone={stateTone(data.state)} label={STATE_LABEL[data.state]} />
          {live ? <button type="button" className="btn danger" disabled={busy} onClick={() => void stop()}>Stop</button> : null}
        </div>
      </header>
      {failure ? <div className="banner">{failure}</div> : null}
      {data.learning_curve ? <CurvePanel id={id} /> : null}
      <section className="panel train-card table-scroll" aria-label="Runs">
        <h2>Runs</h2>
        <table>
          <thead>
            <tr><th>Variation</th><th>State</th><th>Progress</th><th>Best validation</th><th>Time</th><th /></tr>
          </thead>
          <tbody>
            {rows.map(({ variant, run }) => (
              <tr key={variant.label}>
                <td>{variant.label}</td>
                <td>{stateOf(run)}</td>
                <td>
                  <div className="train-progress-cell">
                    <Bar value={run?.step ?? 0} max={run?.total_steps ?? 0} label={`${run ? trainPercent(run) : 0}% done`} />
                    <span className="muted">{run?.total_steps ? `${run.step.toLocaleString()} / ${run.total_steps.toLocaleString()} steps` : 'Not started'}</span>
                  </div>
                </td>
                <td>{run?.best ? `loss ${formatMetric(run.best.val_loss)}` : '—'}</td>
                <td><span className="train-nowrap">{formatDuration(run?.seconds)}</span></td>
                <td>{run ? <Link to={`/train/${run.id}`}>Open</Link> : null}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section className="panel train-card table-scroll" aria-label="Comparison">
        <h2>Comparison</h2>
        {ranked.length === 0 ? (
          <p className="muted">Results show here as runs finish.</p>
        ) : (
          <>
            <table>
              <thead>
                <tr><th>Variation</th><th>Best validation loss</th><th>Time</th><th /></tr>
              </thead>
              <tbody>
                {ranked.map((run) => (
                  <tr key={run.id}>
                    <td>{run.variant ?? run.name}</td>
                    <td>{formatMetric(run.best?.val_loss)}</td>
                    <td><span className="train-nowrap">{formatDuration(run.seconds)}</span></td>
                    <td>{run.id === best?.id ? <span className="pill ok">Best</span> : null}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {ranked.length >= 2 ? (
              <p>
                <Link className="btn" to={`/train/compare?ids=${ranked.map((run) => run.id).join(',')}`}>Compare these runs</Link>
              </p>
            ) : null}
          </>
        )}
      </section>
    </div>
  )
}

export function ExperimentPage() {
  const { experimentId = '' } = useParams()
  return <Inner key={experimentId} id={experimentId} />
}
