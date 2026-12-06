import { useCallback, useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { compareTrainRuns, evaluateTraining, getTrainVerdict, type CompareRunInfo, type TrainCompare } from '../../api'
import { JobStatus, useJob } from '../../components/JobStatus'
import { GlossaryButton } from '../../components/Term'
import { formatDuration, formatGb, formatMetric } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { CompareChart, type CompareSeries } from './CompareChart'
import { formatEnergy, showValue } from './trainFormat'
import './train.css'

const idOf = (value: string | { run_id?: string } | null) => (typeof value === 'string' ? value : (value?.run_id ?? null))

/** Link to the base-versus-tuned diff of a run that was scored. */
function DiffLink({ runId }: { runId: string }) {
  const [href, setHref] = useState<string | null>(null)
  useEffect(() => {
    let stop = false
    getTrainVerdict(runId, 'test')
      .then((verdict) => {
        const left = idOf(verdict.base)
        const right = idOf(verdict.tuned)
        if (!stop && verdict.ready && left && right) setHref(`/leaderboard/diff?left=${left}&right=${right}`)
      })
      .catch(() => undefined)
    return () => {
      stop = true
    }
  }, [runId])
  return href ? <Link to={href}>Compare diff</Link> : null
}

/** Score a run against its base on Test, right from the comparison. */
function EvaluateShortcut({ runId, onDone }: { runId: string; onDone: () => void }) {
  const [jobId, setJobId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const job = useJob(jobId, (done) => {
    if (done.status === 'succeeded') onDone()
  })
  const running = job != null && (job.status === 'queued' || job.status === 'running')
  async function start() {
    setError(null)
    try {
      setJobId((await evaluateTraining(runId, 'test')).job.id)
    } catch (err) {
      setError(errorMessage(err))
    }
  }
  return (
    <div className="train-evaluate">
      <button type="button" className="btn" disabled={running} onClick={() => void start()}>Evaluate</button>
      {error ? <span className="train-hint bad">{error}</span> : null}
      <JobStatus job={job} showLog={false} />
    </div>
  )
}

function Head({ run, index }: { run: CompareRunInfo; index: number }) {
  return (
    <th>
      <span className="train-name-cell"><i className={`train-swatch c${index}`} />
        <Link to={`/train/${run.id}`}>{run.name}</Link>
      </span>
    </th>
  )
}

export function TrainComparePage() {
  const [params] = useSearchParams()
  const ids = (params.get('ids') ?? '').split(',').filter(Boolean)
  const key = ids.join(',')
  const [data, setData] = useState<TrainCompare | null>(null)
  const [error, setError] = useState<string | null>(null)
  const valid = ids.length >= 2 && ids.length <= 6

  const load = useCallback(() => {
    compareTrainRuns(key.split(','))
      .then((res) => {
        setData(res)
        setError(null)
      })
      .catch((err: unknown) => setError(errorMessage(err)))
  }, [key])
  useEffect(() => {
    if (valid) load()
  }, [valid, load])

  const runs = data?.runs ?? []
  const curves = (pick: (c: TrainCompare['curves'][string]) => Array<[number, number]>): CompareSeries[] =>
    runs.map((run, index) => ({ id: run.id, name: run.name, color: index, points: data?.curves[run.id] ? pick(data.curves[run.id]) : [] }))
  const trainLoss = curves((c) => c.steps.map((s) => [s.step, s.loss]))
  const valLoss = curves((c) => c.evals.filter((e) => e.val_loss != null).map((e) => [e.step, e.val_loss as number]))

  return (
    <div className="train-page train-compare">
      <Link className="back-link" to="/train">← Train</Link>
      <header className="page-head">
        <div>
          <h1>Compare runs</h1>
        </div>
        <GlossaryButton />
      </header>
      {!valid ? <div className="banner">Pick 2 to 6 runs on the Train page to compare them.</div> : null}
      {error ? <div className="banner">{error}</div> : null}
      {valid && !data && !error ? <p className="muted">Loading…</p> : null}
      {data ? (
        <>
          <div className="train-charts">
            <section className="panel">
              <h2>Training loss</h2>
              <CompareChart series={trainLoss} yLabel="Loss" label="Training loss of each run over steps" />
            </section>
            <section className="panel">
              <h2>Validation loss</h2>
              <CompareChart series={valLoss} yLabel="Loss" label="Validation loss of each run at each check" dots />
            </section>
          </div>
          <section className="panel train-card table-scroll" aria-label="Settings that differ">
            <h2>Settings that differ</h2>
            {data.diff.length === 0 ? (
              <p className="muted">These runs have the same settings.</p>
            ) : (
              <table>
                <thead>
                  <tr><th>Setting</th>{runs.map((run, index) => <Head key={run.id} run={run} index={index} />)}</tr>
                </thead>
                <tbody>
                  {data.diff.map((row) => (
                    <tr key={row.path}>
                      <td>{row.label}</td>
                      {runs.map((run) => <td key={run.id} className="mono">{showValue(row.values[run.id])}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
          <section className="panel train-card table-scroll" aria-label="Results">
            <h2>Results</h2>
            <table>
              <thead>
                <tr><th>Result</th>{runs.map((run, index) => <Head key={run.id} run={run} index={index} />)}</tr>
              </thead>
              <tbody>
                <tr><td>Best validation</td>{runs.map((run) => <td key={run.id}>{run.best?.val_loss != null ? `loss ${formatMetric(run.best.val_loss)}${run.best.val_score != null ? ` · score ${formatMetric(run.best.val_score)}` : ''}` : '—'}</td>)}</tr>
                <tr><td>Time</td>{runs.map((run) => <td key={run.id}>{formatDuration(run.seconds)}</td>)}</tr>
                <tr><td>Energy</td>{runs.map((run) => <td key={run.id}>{formatEnergy(run.energy_j)}</td>)}</tr>
                <tr><td>Peak memory</td>{runs.map((run) => <td key={run.id}>{run.peak_mem_gb != null ? formatGb(run.peak_mem_gb) : '—'}</td>)}</tr>
                <tr>
                  <td>Test score</td>
                  {runs.map((run) => (
                    <td key={run.id}>
                      {run.test ? (
                        <>
                          <span>{run.test.metric.replaceAll('_', ' ')} {formatMetric(run.test.value)}</span> <DiffLink runId={run.id} />
                        </>
                      ) : run.summary.state === 'succeeded' && run.summary.result_model_id ? (
                        <EvaluateShortcut runId={run.id} onDone={load} />
                      ) : (
                        '—'
                      )}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </section>
        </>
      ) : null}
    </div>
  )
}
