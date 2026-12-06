import { useEffect, useState } from 'react'
import { cancelJob, getJob, jobIsActive, type Job } from '../api'

/** Polls one background job until it finishes. Calls onDone once with the final state. */
export function useJob(jobId: string | null, onDone?: (job: Job) => void) {
  const [job, setJob] = useState<Job | null>(null)
  useEffect(() => {
    if (!jobId) {
      setJob(null)
      return
    }
    let stop = false
    let timer: number | undefined
    const tick = () => {
      getJob(jobId)
        .then((next) => {
          if (stop) return
          setJob(next)
          if (jobIsActive(next)) timer = window.setTimeout(tick, 1000)
          else onDone?.(next)
        })
        .catch(() => {
          if (!stop) timer = window.setTimeout(tick, 2000)
        })
    }
    tick()
    return () => {
      stop = true
      window.clearTimeout(timer)
    }
    // onDone is intentionally not a dependency: callers pass inline callbacks.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId])
  return job
}

const KIND_LABEL: Record<string, string> = {
  'dataset-build': 'Dataset build',
  'model-download': 'Download',
  serve: 'Serve',
  'serve-stop': 'Stop serving',
  'pipeline-run': 'Run',
  sweep: 'Batch',
  train: 'Training',
  'train-experiment': 'Experiment',
  'eval-suite': 'Eval suite',
  rejudge: 'Judge pass',
}

export function JobStatus({ job, showLog = true }: { job: Job | null; showLog?: boolean }) {
  if (!job) return null
  const { done, total, message } = job.progress
  const pct = total > 0 ? Math.round((done / total) * 100) : null
  const active = jobIsActive(job)
  return (
    <div className={`job-status job-${job.status}`} role="status">
      <div className="job-head">
        <span>{KIND_LABEL[job.kind] ?? job.kind}</span>
        <strong>{job.status}</strong>
        {pct != null ? <span>{pct}% · {done}/{total}</span> : null}
        {message ? <span className="muted">{message}</span> : null}
        {active ? (
          <button type="button" className="btn" onClick={() => void cancelJob(job.id)}>
            Stop
          </button>
        ) : null}
      </div>
      {pct != null ? <progress max={total} value={done} /> : active ? <progress /> : null}
      {job.error ? <p className="error">{job.error}</p> : null}
      {showLog && job.log.length && !active ? <pre className="job-log">{job.log.slice(-20).join('\n')}</pre> : null}
    </div>
  )
}
