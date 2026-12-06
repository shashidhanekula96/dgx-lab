import { useRef, useState } from 'react'
import { getTrainRun, lrFind, type LrFindResult, type TrainConfig } from '../../api'
import { JobStatus, useJob } from '../../components/JobStatus'
import { Term } from '../../components/Term'
import { errorMessage } from '../../lib/terms'
import { LrChart } from './LrChart'
import { lrText } from './lrMath'

/** A short run that sweeps the learning rate, then a chart with a suggestion. */
export function LrFinder({ config, onUse }: { config: TrainConfig; onUse: (lr: number) => void }) {
  const [jobId, setJobId] = useState<string | null>(null)
  const [result, setResult] = useState<LrFindResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const runRef = useRef<string | null>(null)
  const job = useJob(jobId, (done) => {
    setBusy(false)
    if (done.status !== 'succeeded' || !runRef.current) return
    getTrainRun(runRef.current)
      .then((detail) => setResult(detail.lr_find ?? null))
      .catch((err: unknown) => setError(errorMessage(err)))
  })

  async function start() {
    setError(null)
    setResult(null)
    setBusy(true)
    try {
      const res = await lrFind({ ...config, name: `${config.name || 'run'}-lr-test`.slice(0, 64) })
      runRef.current = res.run.id
      setJobId(res.job.id)
    } catch (err) {
      setError(errorMessage(err))
      setBusy(false)
    }
  }

  return (
    <section className="panel train-card train-lrfind" aria-label="Find a learning rate">
      <header className="train-lrfind-head">
        <h2>Learning rate finder</h2>
        <button type="button" className="btn" disabled={busy} onClick={() => void start()}>Find a learning rate</button>
      </header>
      <p className="muted">A short <Term id="lrRangeTest">range test</Term> tries many rates and shows which works best. Nothing is saved.</p>
      {error ? <div className="banner">{error}</div> : null}
      <JobStatus job={job} showLog={false} />
      {result ? (
        <div className="train-lrfind-result">
          <LrChart curve={result.curve} suggested={result.suggested_lr} />
          {result.suggested_lr ? (
            <div className="train-lrfind-use">
              <span>Suggested: <strong>{lrText(result.suggested_lr)}</strong></span>
              <button type="button" className="btn solid" onClick={() => onUse(result.suggested_lr as number)}>Use this</button>
            </div>
          ) : (
            <p className="muted">The curve has no clear low point, so there is no suggestion.</p>
          )}
        </div>
      ) : null}
    </section>
  )
}
