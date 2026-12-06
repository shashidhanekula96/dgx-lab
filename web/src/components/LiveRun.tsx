import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { getPipelineProgress, type PipelineProgress } from '../api'
import { useStopRun } from '../hooks/useStopRun'
import { TrainingContext, useActiveTraining } from '../hooks/activeTraining'
import { trainPercent, useTraining } from '../hooks/useTraining'
import type { TrainSummary } from '../api'
import '../pages/train/train.css'
import { formatDuration } from '../lib/format'

const idle: PipelineProgress = {
  active: false,
  phase: 'idle',
  done: 0,
  total: 0,
  message: '',
  elapsed_s: null,
  cases_per_s: null,
  eta_s: null,
}

const LiveRunContext = createContext<PipelineProgress>(idle)

export function LiveRunProvider({ children }: { children: ReactNode }) {
  const [progress, setProgress] = useState<PipelineProgress>(idle)
  const training = useTraining()
  useEffect(() => {
    let stop = false
    const apply = (next: Partial<PipelineProgress>) => {
      const active = Boolean(next.active)
      setProgress({
        active,
        phase: next.phase ?? (active ? 'scoring' : 'idle'),
        done: next.done ?? 0,
        total: next.total ?? 0,
        message: next.message ?? '',
        elapsed_s: next.elapsed_s ?? null,
        cases_per_s: next.cases_per_s ?? null,
        eta_s: next.eta_s ?? null,
        model_id: next.model_id,
        dataset_id: next.dataset_id,
        split: next.split,
        runner: next.runner,
        row_limit: next.row_limit,
        started_at: next.started_at,
        updated_at: next.updated_at,
        pid: next.pid,
        stop_requested: next.stop_requested,
        mode: next.mode,
        task: next.task,
        library_id: next.library_id,
        settings_label: next.settings_label,
        concurrency: next.concurrency,
        has_system_prompt: next.has_system_prompt,
        live: next.live,
      })
    }
    const tick = () => {
      getPipelineProgress()
        .then((next) => {
          if (!stop) apply(next)
        })
        .catch(() => undefined)
    }
    tick()
    const timer = window.setInterval(tick, 1000)
    return () => {
      stop = true
      window.clearInterval(timer)
    }
  }, [])
  return (
    <LiveRunContext.Provider value={progress}>
      <TrainingContext.Provider value={training.active}>{children}</TrainingContext.Provider>
    </LiveRunContext.Provider>
  )
}

export function useLiveRun() {
  return useContext(LiveRunContext)
}

export function LiveRunChip() {
  const progress = useLiveRun()
  const training = useActiveTraining()
  const scoring = progress.active
  const label = training
    ? `Training ${trainPercent(training)}%`
    : !scoring
    ? 'Idle'
    : progress.total > 0
      ? `Scoring ${progress.done}/${progress.total}`
      : progress.dataset_id
        ? `Scoring ${progress.dataset_id}`
        : 'Scoring'
  const text = (
    <>
      <span className="live-dot" />
      {label}
    </>
  )
  return training ? (
    <Link className="live-chip on train-chip" to={`/train/${training.id}`}>{text}</Link>
  ) : (
    <div className={scoring ? 'live-chip on' : 'live-chip'}>{text}</div>
  )
}

/** Compact strip for a training run, on every page except that run's own page. */
function TrainingStrip({ run }: { run: TrainSummary }) {
  const { pathname } = useLocation()
  if (pathname === `/train/${run.id}`) return null
  const percent = trainPercent(run)
  const eta = run.step > 0 && run.seconds ? (run.seconds / run.step) * Math.max(0, run.total_steps - run.step) : null
  return (
    <section className="live-strip on train-strip" aria-live="polite">
      <div className="live-head">
        <strong>Training {percent}%</strong>
        <span>
          {run.name}
          {run.total_steps > 0 ? ` · step ${run.step.toLocaleString()}/${run.total_steps.toLocaleString()}` : ''}
          {eta != null ? ` · about ${formatDuration(eta)} left` : ''}
        </span>
        <Link to={`/train/${run.id}`}>Details</Link>
      </div>
      <progress max={Math.max(run.total_steps, 1)} value={run.step} aria-label="Training progress" />
    </section>
  )
}

/** Compact strip on every page except Run, which shows the full live panel instead. */
export function LiveRunBanner() {
  const training = useActiveTraining()
  return (
    <>
      {training ? <TrainingStrip run={training} /> : null}
      <ScoringBanner />
    </>
  )
}

function ScoringBanner() {
  const progress = useLiveRun()
  const { pathname } = useLocation()
  const { stopping, stopError, stop: onStop } = useStopRun()
  if (!progress.active || pathname === '/run') return null
  const percent = progress.total > 0 ? Math.min(100, Math.round((progress.done / progress.total) * 100)) : 0
  const what = [progress.model_id, progress.dataset_id].filter(Boolean).join(' on ')
  const verb = progress.phase === 'starting' ? 'Starting' : progress.phase === 'judging' ? 'Judging' : 'Scoring'
  return (
    <section className="live-strip on" aria-live="polite">
      <div className="live-head">
        <strong>{verb}</strong>
        <span>
          {what || 'a run'}
          {progress.total > 0 ? ` · ${progress.done}/${progress.total}` : ''}
          {progress.eta_s != null ? ` · about ${formatDuration(progress.eta_s)} left` : ''}
        </span>
        <Link to="/run">Details</Link>
        <button className="btn" type="button" onClick={() => void onStop()} disabled={stopping || progress.stop_requested}>
          {stopping || progress.stop_requested ? 'Stopping' : 'Stop'}
        </button>
      </div>
      <div className="live-track" aria-hidden="true">
        <div className="live-fill" style={{ width: `${percent}%` }} />
      </div>
      {stopError ? <p className="live-meta">{stopError}</p> : null}
    </section>
  )
}
