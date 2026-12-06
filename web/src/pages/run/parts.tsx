// Pieces shared by the run tabs.
import { useState, type ReactNode } from 'react'
import type { RunDetails, RunReport } from '../../api'
import { formatMetric, formatScore } from '../../lib/format'

export function Loading() {
  return <p className="muted">Loading…</p>
}

export function CopyBlock({ title, text, hint, sub }: { title: string; text: string; hint?: string; sub?: boolean }) {
  const [copied, setCopied] = useState(false)
  const [failed, setFailed] = useState(false)

  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setFailed(false)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      setFailed(true)
    }
  }

  return (
    <section className={sub ? "section sub" : "section"}>
      {sub ? <h3 title={hint}>{title}</h3> : <h2 title={hint}>{title}</h2>}
      <div className="copy-block">
        <pre className="full-text">{text}</pre>
        <button className="btn" type="button" onClick={() => void copy()}>{copied ? 'Copied' : 'Copy'}</button>
      </div>
      {failed ? <div className="banner warn">Copy is not available in this browser.</div> : null}
    </section>
  )
}

export function KeyValues({ rows, plain }: { rows: Array<[string, ReactNode]>; plain?: boolean }) {
  return (
    <div className="panel">
      <table className="kv">
        <tbody>
          {rows.map(([key, value]) => (
            <tr key={key}>
              <td>{key}</td>
              <td className={plain ? undefined : "mono"}>{value}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** A number tile with a label and an optional hint. */
export function Stat({ label, value, hint, title }: { label: string; value: string; hint?: string; title?: string }) {
  return (
    <article className="metric" title={title}>
      <div className="k">{label}</div>
      <div className="v">{value}</div>
      {hint ? <div className="s">{hint}</div> : null}
    </article>
  )
}

/** The first line a person needs: the score, its interval, and whether it passed. */
export function Verdict({ report, details }: { report: RunReport; details: RunDetails | null }) {
  const metrics = report.metrics
  const quality = details?.quality
  const gates = (quality?.gates ?? metrics?.kpi?.gates ?? []) as Array<{ ok: boolean }>
  const passed = gates.filter((gate) => gate.ok).length
  const status = String(report.meta?.status ?? '')
  const ok = status === 'passed' || (gates.length > 0 && passed === gates.length)
  const name = quality?.primary.name ?? metrics?.primary ?? null
  const value = quality?.primary.value ?? metrics?.primary_value ?? null
  const ci = quality?.primary.ci ?? (metrics?.interval ? [metrics.interval.low, metrics.interval.high] : null)
  const lift = quality?.lift.over_floor ?? report.baseline?.lift ?? null
  const gap = quality?.lift.gap_to_ceiling ?? report.oracle?.gap ?? null

  return (
    <section className="panel verdict">
      <div className="verdict-score">
        <div className="verdict-value">{formatScore(name, value)}</div>
        {ci ? <div className="muted" title="95% confidence interval">95% interval {formatMetric(ci[0])} to {formatMetric(ci[1])}</div> : null}
      </div>
      <div className="verdict-facts">
        <span className={`pill ${ok ? 'ok' : 'fail'}`}>
          {ok ? 'Met every target' : 'Missed a target'}
          {gates.length ? ` · ${passed}/${gates.length} targets` : ''}
        </span>
        {lift != null ? <span title="How far above the Floor, the no-model baseline">Lift over Floor {formatMetric(lift)}</span> : null}
        {gap != null ? <span title="How far below a perfect score this run is">Gap to perfect {formatMetric(gap)}</span> : null}
      </div>
      {quality?.summary ? <p className="verdict-summary">{quality.summary}</p> : null}
    </section>
  )
}
