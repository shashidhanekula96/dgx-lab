import { useLiveRun } from '../../components/LiveRun'
import { useStopRun } from '../../hooks/useStopRun'
import type { LiveStats, PipelineProgress } from '../../api'
import { formatDuration, formatMs, formatRows } from '../../lib/format'
import { modeLabel } from '../../lib/terms'
import { Stat } from './parts'
import './live.css'

const PHASE: Record<string, string> = { starting: 'Starting', scoring: 'Scoring', judging: 'Judging' }

function pct(value: number | null) {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}

/** Plain-language reasons the run is taking as long as it is. At most two lines. */
function reasons(progress: PipelineProgress, live: LiveStats): string[] {
  const out: string[] = []
  const latency = live.latency_ms
  if (!latency || live.rows < 3) return out
  const sequential = live.concurrency <= 1 && progress.mode === 'endpoint'
  if (sequential && latency.p50 >= 300 && progress.total - progress.done > 50) {
    out.push(
      `Requests go out one at a time, about ${formatMs(latency.p50)} each. Raise concurrency in Models → Settings to overlap them.`,
    )
  }
  if (live.avg_output_tokens != null && live.avg_output_tokens >= 100) {
    out.push(
      `The model writes about ${Math.round(live.avg_output_tokens)} tokens per row, so time goes to generation. Thinking off or a lower max tokens cuts it.`,
    )
  }
  if (latency.p95 > latency.p50 * 3 && latency.p50 > 0) {
    out.push(`The slowest 5% of requests take over ${formatMs(latency.p95)}, about ${Math.round(latency.p95 / latency.p50)}× the typical one.`)
  }
  return out.slice(0, 2)
}

function Trail({ values }: { values: number[] }) {
  if (values.length < 2) return null
  const top = Math.max(...values, 1)
  const path = values.map((v, k) => `${k ? 'L' : 'M'}${((k / (values.length - 1)) * 100).toFixed(1)} ${(22 - (v / top) * 20).toFixed(1)}`).join(' ')
  return (
    <svg className="live-trail" viewBox="0 0 100 24" preserveAspectRatio="none" role="img" aria-label="GPU power, recent samples">
      <path d={path} />
    </svg>
  )
}

/** The experiment as it runs: what is being scored, with which settings, and how it is going so far. */
export function LivePanel() {
  const progress = useLiveRun()
  const { stopping, stopError, stop } = useStopRun()
  if (!progress.active) return null
  const live = progress.live
  const percent = progress.total > 0 ? Math.min(100, Math.round((progress.done / progress.total) * 100)) : 0
  const what = [progress.model_id, progress.dataset_id].filter(Boolean).join(' on ')
  const split = [progress.split, progress.total ? `${progress.total.toLocaleString()} rows` : formatRows(progress.row_limit)].filter(Boolean).join(' · ')
  const hints = live ? reasons(progress, live) : []
  return (
    <section className="panel live-panel" aria-live="polite">
      <header className="live-panel-head">
        <div>
          <h2>
            {PHASE[progress.phase] ?? 'Scoring'} {what || 'a run'}
          </h2>
          <p className="muted">
            {[split, progress.mode ? modeLabel(progress.mode) : null, progress.task, progress.library_id]
              .filter(Boolean)
              .join(' · ')}
          </p>
        </div>
        <button className="btn" type="button" onClick={() => void stop()} disabled={stopping || progress.stop_requested}>
          {stopping || progress.stop_requested ? 'Stopping' : 'Stop'}
        </button>
      </header>
      <div className="live-bar">
        <progress max={Math.max(progress.total, 1)} value={progress.done} aria-label="Rows scored" />
        <span>
          {progress.done.toLocaleString()} / {progress.total.toLocaleString()} rows · {percent}%
        </span>
      </div>
      <p className="live-line">
        <b>Settings</b> {progress.settings_label || 'model defaults'}
        {progress.has_system_prompt ? ' · base prompt set' : ''}
      </p>
      <div className="metrics live-stats">
        <Stat label="Elapsed" value={formatDuration(progress.elapsed_s)} hint={progress.eta_s != null ? `about ${formatDuration(progress.eta_s)} left` : undefined} />
        <Stat
          label="Speed"
          value={progress.cases_per_s != null ? `${progress.cases_per_s.toFixed(progress.cases_per_s < 10 ? 2 : 1)} rows/s` : '—'}
          hint={live ? `${live.concurrency} at a time` : undefined}
        />
        {live ? (
          <>
            <Stat label="Correct so far" value={pct(live.accuracy)} hint={`of ${live.rows.toLocaleString()} scored`} title="Share of rows scored so far that match the expected answer" />
            <Stat
              label="Latency"
              value={live.latency_ms ? `p50 ${formatMs(live.latency_ms.p50)}` : '—'}
              hint={live.latency_ms ? `p95 ${formatMs(live.latency_ms.p95)} · last ${formatMs(live.latency_ms.last)}` : undefined}
            />
            <Stat
              label="Tokens per row"
              value={live.avg_output_tokens != null ? `${Math.round(live.avg_output_tokens)}` : '—'}
              hint={live.tokens_per_s != null ? `${Math.round(live.tokens_per_s)} tokens/s` : undefined}
            />
            <Stat label="GPU" value={live.power_w != null ? `${Math.round(live.power_w)} W` : '—'} hint={live.memory_gb != null ? `${live.memory_gb.toFixed(1)} GB in use` : undefined} />
          </>
        ) : null}
      </div>
      {live ? <Trail values={live.power_trail} /> : null}
      {hints.map((text) => (
        <p key={text} className="live-why">{text}</p>
      ))}
      {live && live.recent.length ? (
        <table className="table live-recent">
          <caption>Latest rows</caption>
          <thead>
            <tr><th>Input</th><th>Expected</th><th>Answered</th><th /><th>Time</th></tr>
          </thead>
          <tbody>
            {[...live.recent].reverse().map((row, index) => (
              <tr key={`${row.id}-${index}`}>
                <td className="live-input" title={row.prompt}>{row.prompt}</td>
                <td>{row.reference}</td>
                <td>{row.prediction}</td>
                <td className={row.ok ? 'live-ok' : 'live-miss'}>{row.ok == null ? '' : row.ok ? '✓' : '✗'}</td>
                <td className="num">{formatMs(row.latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {progress.phase !== 'scoring' || live ? null : <p className="muted">Detailed numbers appear for model runs once the first rows finish.</p>}
      {stopError ? <p className="error">{stopError}</p> : null}
    </section>
  )
}
