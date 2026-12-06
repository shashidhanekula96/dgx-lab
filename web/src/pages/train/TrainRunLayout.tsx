import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useNavigate, useParams } from 'react-router-dom'
import {
  cancelTraining,
  cleanRun,
  deleteTraining,
  getTrainMetrics,
  getTrainRun,
  previewDeleteTraining,
  rerunTraining,
  resumeTraining,
  trainActive,
  type TrainDeleted,
} from '../../api'
import { ConfirmDelete } from '../../components/ConfirmDelete'
import { StatusDot } from '../../components/StatusDot'
import { usePoll } from '../../hooks/usePoll'
import { useServing } from '../../hooks/useServing'
import { errorMessage } from '../../lib/terms'
import { formatDisk } from './trainFormat'
import { STATE_LABEL, stateTone } from './trainState'
import type { TrainOutlet } from './outlet'
import './train.css'

const TABS = [
  { to: '', label: 'Progress', end: true },
  { to: 'settings', label: 'Settings', end: false },
  { to: 'data', label: 'Data', end: false },
  { to: 'results', label: 'Results', end: false },
] as const

type Ask = 'stop' | 'resume' | null

function Inner({ runId }: { runId: string }) {
  const navigate = useNavigate()
  const { servedModel } = useServing()
  const [fast, setFast] = useState(true)
  const detail = usePoll(() => getTrainRun(runId), fast ? 1000 : 30000)
  const metrics = usePoll(() => getTrainMetrics(runId), fast ? 2000 : 30000)
  const [ask, setAsk] = useState<Ask>(null)
  const [deletion, setDeletion] = useState<TrainDeleted | null>(null)
  const [withModel, setWithModel] = useState(false)
  const [busy, setBusy] = useState(false)
  const [tidy, setTidy] = useState<{ freed_mb: number; removed: string[] } | null>(null)
  const [error, setError] = useState<string | null>(null)

  const state = detail.data?.status.state
  const active = state === undefined || trainActive(state)
  useEffect(() => {
    setFast(active)
    // One last read of the curves when the run settles.
    if (!active) void metrics.refresh()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active])

  async function act(work: () => Promise<unknown>) {
    setBusy(true)
    setError(null)
    try {
      await work()
      setAsk(null)
      await Promise.all([detail.refresh(), metrics.refresh()])
      setFast(true)
    } catch (err) {
      setError(errorMessage(err))
      setAsk(null)
    } finally {
      setBusy(false)
    }
  }

  async function remove() {
    setBusy(true)
    try {
      await deleteTraining(runId, withModel)
      navigate('/train')
    } catch (err) {
      setError(errorMessage(err))
      setDeletion(null)
      setBusy(false)
    }
  }

  async function askClean() {
    setError(null)
    try {
      setTidy(await cleanRun(runId, true))
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function clean() {
    setBusy(true)
    try {
      await cleanRun(runId, false)
      setTidy(null)
      await detail.refresh()
    } catch (err) {
      setError(errorMessage(err))
      setTidy(null)
    } finally {
      setBusy(false)
    }
  }

  async function askDelete() {
    setError(null)
    try {
      setWithModel(false)
      setDeletion(await previewDeleteTraining(runId))
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  if (!detail.data) {
    return (
      <div className="train-page">
        <Link className="back-link" to="/train">← Train</Link>
        {detail.error ? <div className="banner">{errorMessage(detail.error)}</div> : <p className="muted">Loading…</p>}
      </div>
    )
  }
  const run = detail.data
  const live = trainActive(run.status.state)
  const canResume = ['cancelled', 'interrupted', 'failed'].includes(run.status.state)
  const outlet: TrainOutlet = { runId, detail: run, metrics: metrics.data, refresh: detail.refresh }

  return (
    <div className="train-page train-run">
      <Link className="back-link" to="/train">← Train</Link>
      <header className="page-head">
        <div className="run-title">
          <h1>{run.summary.name}</h1>
          <small className="muted">
            {run.summary.base_model} on {run.summary.dataset_id} · {run.settings_label}
            {run.disk_mb != null ? ` · ${formatDisk(run.disk_mb)} on disk` : ''}
          </small>
        </div>
        <div className="head-actions">
          <StatusDot tone={stateTone(run.status.state)} label={STATE_LABEL[run.status.state]} />
          {live ? <button type="button" className="btn" disabled={busy} onClick={() => setAsk('stop')}>Stop</button> : null}
          {canResume ? (
            <button type="button" className="btn" disabled={busy} onClick={() => (servedModel ? setAsk('resume') : void act(() => resumeTraining(runId)))}>Resume</button>
          ) : null}
          {!live ? (
            <button type="button" className="btn" disabled={busy} onClick={() => void act(() => rerunTraining(runId).then((res) => navigate(`/train/${res.run.id}`)))}>Rerun</button>
          ) : null}
          <button type="button" className="btn" onClick={() => navigate(`/train/new?from=${runId}`)}>Use these settings</button>
          {!live ? <button type="button" className="btn" disabled={busy} onClick={() => void askClean()}>Clean checkpoints</button> : null}
          <button type="button" className="btn danger" disabled={busy} onClick={() => void askDelete()}>Delete</button>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      <nav className="run-tabs">
        {TABS.map((tab) => (
          <NavLink key={tab.label} to={tab.to || '.'} end={tab.end}>
            {tab.label}
          </NavLink>
        ))}
      </nav>
      <Outlet context={outlet} />
      {ask === 'stop' ? (
        <div className="overlay" role="dialog" aria-modal="true" aria-label="Stop training">
          <div className="modal">
            <h2>Stop this training run?</h2>
            <p className="muted">It saves a checkpoint at the current step, so you can resume later.</p>
            <div className="form-row">
              <button type="button" className="btn" onClick={() => setAsk(null)}>Keep training</button>
              <button type="button" className="btn danger" disabled={busy} onClick={() => void act(() => cancelTraining(runId))}>Stop training</button>
            </div>
          </div>
        </div>
      ) : null}
      {ask === 'resume' ? (
        <div className="overlay" role="dialog" aria-modal="true" aria-label="Resume training">
          <div className="modal">
            <h2>Stop the server and resume?</h2>
            <p className="muted">{servedModel} is being served. Training needs the whole GPU.</p>
            <div className="form-row">
              <button type="button" className="btn" onClick={() => setAsk(null)}>Cancel</button>
              <button type="button" className="btn solid" disabled={busy} onClick={() => void act(() => resumeTraining(runId, true))}>Stop the server and resume</button>
            </div>
          </div>
        </div>
      ) : null}
      {tidy ? (
        <div className="overlay" role="dialog" aria-modal="true" aria-label="Clean checkpoints">
          <div className="modal">
            <h2>Clean checkpoints?</h2>
            <p className="muted">
              {tidy.freed_mb > 0
                ? `This frees ${formatDisk(tidy.freed_mb)} by removing ${tidy.removed.length} saved ${tidy.removed.length === 1 ? 'checkpoint' : 'checkpoints'}. The best one and the final weights stay.`
                : 'There is nothing to clean: only the best checkpoint and the final weights are left.'}
            </p>
            <div className="form-row">
              <button type="button" className="btn" onClick={() => setTidy(null)}>Cancel</button>
              <button type="button" className="btn solid" disabled={busy || tidy.freed_mb <= 0} onClick={() => void clean()}>Clean</button>
            </div>
          </div>
        </div>
      ) : null}
      {deletion ? (
        <ConfirmDelete
          title="Delete this training run"
          paths={withModel && deletion.model ? [...deletion.paths, ...deletion.model.paths] : deletion.paths}
          busy={busy}
          extra={deletion.model ? <MadeModel model={deletion.model} checked={withModel} onChange={setWithModel} /> : null}
          onCancel={() => setDeletion(null)}
          onConfirm={() => void remove()}
        />
      ) : null}
    </div>
  )
}

/** The model this run registered, with the choice to delete it too. Off by default; disabled while it is served or scored. */
function MadeModel({ model, checked, onChange }: { model: NonNullable<TrainDeleted['model']>; checked: boolean; onChange: (next: boolean) => void }) {
  return (
    <div className="train-made-model">
      <p className="muted">This run made the model <strong>{model.name}</strong> ({model.id}).{checked ? '' : ' It is kept unless you tick the box.'}</p>
      <label className="check">
        <input type="checkbox" checked={checked} disabled={Boolean(model.blocker)} onChange={(event) => onChange(event.target.checked)} />
        Also delete the model it made
      </label>
      {model.blocker ? <p className="muted">{model.blocker}.</p> : null}
    </div>
  )
}

export function TrainRunLayout() {
  const { runId = '' } = useParams()
  return <Inner key={runId} runId={runId} />
}
