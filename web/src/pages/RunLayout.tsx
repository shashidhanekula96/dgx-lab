import { useEffect, useMemo, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate, useParams } from 'react-router-dom'
import {
  deleteRun,
  getCases,
  getReport,
  getRunDetails,
  previewDeleteRun,
  type RunCase,
  type RunDetails,
  type RunMetaWithSettings,
  type RunReport,
} from '../api'
import { CaseInspector } from '../components/CaseInspector'
import { ConfirmDelete } from '../components/ConfirmDelete'
import { runLabel } from '../lib/format'
import { errorMessage, modeLabel } from '../lib/terms'
import { statusLabel, statusTone } from '../lib/tone'
import type { RunOutlet } from './run/outlet'
import './runs.css'
import './run/charts.css'

const TABS = [
  { to: '', label: 'Overview', end: true },
  { to: 'prompt', label: 'Prompt', end: false },
  { to: 'speed', label: 'Speed', end: false },
  { to: 'quality', label: 'Quality', end: false },
  { to: 'cases', label: 'Cases', end: false },
  { to: 'reproduce', label: 'Reproduce', end: false },
] as const

export function RunLayout() {
  const { runId = '' } = useParams()
  const location = useLocation()
  const navigate = useNavigate()
  const [report, setReport] = useState<RunReport | null>(null)
  const [details, setDetails] = useState<RunDetails | null>(null)
  const [detailsLoaded, setDetailsLoaded] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [cases, setCases] = useState<RunCase[]>([])
  const [casesLoaded, setCasesLoaded] = useState(false)
  const [inspected, setInspected] = useState<RunCase | null>(null)
  const [pending, setPending] = useState(false)
  const [paths, setPaths] = useState<string[]>([])
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!runId) return
    let current = true
    setReport(null)
    setDetails(null)
    setDetailsLoaded(false)
    setCases([])
    setCasesLoaded(false)
    setInspected(null)
    setError(null)
    getReport(runId)
      .then((next) => {
        if (current) setReport(next)
      })
      .catch((err: unknown) => {
        if (current) setError(errorMessage(err))
      })
    getRunDetails(runId)
      .then((next) => {
        if (!current) return
        setDetails(next)
        setDetailsLoaded(true)
      })
      .catch(() => {
        if (current) setDetailsLoaded(true)
      })
    return () => {
      current = false
    }
  }, [runId])

  const needCases = /\/(prompt|speed|quality|cases)\/?$/.test(location.pathname)
  useEffect(() => {
    if (!runId || !needCases || casesLoaded) return
    let current = true
    getCases(runId)
      .then((res) => {
        if (!current) return
        setCases(res.cases)
        setCasesLoaded(true)
      })
      .catch((err: unknown) => {
        if (!current) return
        setCasesLoaded(true)
        setError(errorMessage(err))
      })
    return () => {
      current = false
    }
  }, [runId, needCases, casesLoaded])

  const byId = useMemo(() => new Map(cases.map((row) => [row.id, row])), [cases])

  const metrics = report?.metrics
  const meta = report?.meta as RunMetaWithSettings | undefined
  const status = String(meta?.status ?? '')
  const datasetId = String(meta?.dataset_id ?? metrics?.dataset_id ?? '')
  const split = String(meta?.split ?? metrics?.split ?? 'gold')
  const runner = String(meta?.runner ?? metrics?.runner ?? '')
  const subject = meta?.model_id || modeLabel(runner)
  const title = datasetId ? `${subject} on ${datasetId} · ${split}` : runLabel(runId)
  const settingsLabel = meta?.settings_label

  async function askDelete() {
    setError(null)
    try {
      const planned = await previewDeleteRun(runId)
      setPaths(planned.paths)
      setPending(true)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function onDelete() {
    setBusy(true)
    try {
      await deleteRun(runId)
      navigate('/runs')
    } catch (err) {
      setError(errorMessage(err))
      setPending(false)
    } finally {
      setBusy(false)
    }
  }

  const outlet: RunOutlet = {
    runId,
    report,
    details,
    detailsLoaded,
    cases,
    casesLoaded,
    openCase: setInspected,
    caseById: (id) => byId.get(id) ?? null,
  }

  return (
    <div className="run-detail">
      <Link className="back-link" to="/runs">← Runs</Link>
      <header className="page-head">
        <div className="run-title">
          <h1>{title}</h1>
          <small className="muted" title={runId}>
            {runLabel(runId)}
            {settingsLabel ? ` · ${settingsLabel}` : ''}
          </small>
        </div>
        <div className="head-actions">
          {status && !report?.metrics ? <span className={`pill ${statusTone(status)}`}>{statusLabel(status)}</span> : null}
          <button className="btn danger" type="button" onClick={() => void askDelete()}>Delete</button>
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
      {inspected ? <CaseInspector row={inspected} onClose={() => setInspected(null)} /> : null}
      {pending ? (
        <ConfirmDelete
          title="Delete this run"
          paths={paths}
          busy={busy}
          onCancel={() => setPending(false)}
          onConfirm={() => void onDelete()}
        />
      ) : null}
    </div>
  )
}
