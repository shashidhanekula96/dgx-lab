import { Link, useOutletContext } from 'react-router-dom'
import type { RunDetails, RunMetaWithSettings } from '../../api'
import { clip, formatDuration, formatMetric, formatMs } from '../../lib/format'
import type { RunOutlet } from './outlet'
import {Loading, Verdict } from './parts'
import { callsNoModel } from './helpers'

function promptPreview(details: RunDetails | null): string | null {
  const s = details?.settings
  if (!s) return null
  const text = s.system_prompt || s.prompt?.system || s.prompt?.user || ''
  return text.trim() ? clip(text, 120) : null
}

function qualityLine(details: RunDetails | null): string | null {
  const q = details?.quality
  if (!q) return null
  const weak = q.by_class[0]
  const top = q.confusions[0]
  if (top) return `Most common mix-up: ${top.gold} read as ${top.pred} (${top.n} rows).`
  if (weak) return `Weakest class: ${weak.label}, F1 ${formatMetric(weak.f1, 2)} over ${weak.support} rows.`
  if (q.miss_reasons[0]) return `Most misses: ${q.miss_reasons[0].name.replaceAll('_', ' ')} (${q.miss_reasons[0].n}).`
  return 'No misses to explain.'
}

export function RunOverviewPage() {
  const { report, details, detailsLoaded } = useOutletContext<RunOutlet>()
  if (!report) return <Loading />
  if (!report.metrics) return <p className="muted">This run has no score yet.</p>

  const label = (report.meta as RunMetaWithSettings).settings_label
  const preview = promptPreview(details)
  const timing = details?.timing
  const noModel = callsNoModel(report)
  const quality = qualityLine(details)

  return (
    <>
      <Verdict report={report} details={details} />
      <div className="run-cards">
        <Link className="panel run-card" to="prompt">
          <h2>Prompt used</h2>
          {noModel ? (
            <p className="muted">No model was called.</p>
          ) : (
            <>
              <p>{label ?? (detailsLoaded ? 'Settings not recorded' : '…')}</p>
              <p className="muted">{preview ?? (detailsLoaded ? 'No system prompt.' : '')}</p>
            </>
          )}
        </Link>
        <Link className="panel run-card" to="speed">
          <h2>How fast</h2>
          {noModel ? (
            <p className="muted">No model was called.</p>
          ) : timing ? (
            <>
              <p className="mono">
                {formatMetric(timing.rows_per_s, 1)} rows/s · p50 {formatMs(timing.latency_ms.p50)} · p95 {formatMs(timing.latency_ms.p95)}
                {' '}· {formatDuration(timing.wall_s)}
              </p>
              {timing.diagnosis.slice(0, 2).map((line) => (
                <p key={line.text} className={line.level === 'warn' ? 'diag-warn' : 'muted'}>{line.text}</p>
              ))}
            </>
          ) : (
            <p className="muted">{detailsLoaded ? 'Not recorded.' : ''}</p>
          )}
        </Link>
        <Link className="panel run-card" to="quality">
          <h2>How well</h2>
          <p className="muted">{quality ?? (detailsLoaded ? 'Not recorded.' : '')}</p>
        </Link>
      </div>
    </>
  )
}
