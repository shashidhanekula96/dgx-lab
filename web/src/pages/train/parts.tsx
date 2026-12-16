import type { Baselines, Preflight, PreflightWarning } from '../../api'
import { Term } from '../../components/Term'
import { formatCount, formatDuration, formatGb } from '../../lib/format'
import type { Tone } from '../../lib/tone'

/** A thin horizontal bar drawn in SVG, so no inline styles are needed. */
export function Bar({ value, max, tone = 'ok', label }: { value: number; max: number; tone?: Tone; label: string }) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0
  return (
    <svg className={`train-bar ${tone}`} viewBox="0 0 100 6" preserveAspectRatio="none" role="img" aria-label={label}>
      <rect className="train-bar-back" width="100" height="6" rx="3" />
      <rect className="train-bar-fill" width={pct} height="6" rx="3" />
    </svg>
  )
}

const WARN_TONE: Record<PreflightWarning['level'], string> = { info: 'info', warn: 'warn', block: 'fail' }

export function Warnings({ warnings, blockers }: { warnings: PreflightWarning[]; blockers: string[] }) {
  if (warnings.length === 0 && blockers.length === 0) return null
  return (
    <ul className="train-warnings">
      {blockers.map((text) => (
        <li key={`b-${text}`} className="fail">{text}</li>
      ))}
      {warnings.map((item) => (
        <li key={`${item.level}-${item.text}`} className={WARN_TONE[item.level]}>{item.text}</li>
      ))}
    </ul>
  )
}

const EASY_SCORE = 0.95 // word counts this good: the task is mostly keywords
const CLOSE_GAP = 0.05 // word counts this close to always guessing one label: the words say little

const share = (value: number) => `${(value * 100).toFixed(1)}%`

/** What two quick CPU models score on the same validation rows, so the trained model's score means something. */
export function BaselinesPanel({ baselines }: { baselines: Baselines }) {
  const { majority, naive_bayes: words } = baselines
  const hint = words >= EASY_SCORE
    ? `This task looks easy: counting words already gets ${share(words)} right, so a large model may not add much.`
    : words - majority < CLOSE_GAP
      ? 'Counting words does barely better than always guessing the most common label, so the words alone say little about the label. Check the labels, and expect training to be hard.'
      : null
  return (
    <section className="panel train-card" aria-label="What a simple model scores">
      <h2>What a simple model scores</h2>
      <p className="muted">
        Two quick <Term id="baseline">baselines</Term>, learned from {formatCount(baselines.n_train)} training rows in seconds on the CPU and checked on the {formatCount(baselines.n_val)} validation rows. The trained model should beat both.
      </p>
      <table className="train-kv">
        <tbody>
          <tr><td><Term id="majorityClass">Always the most common label</Term></td><td>{share(majority)} right</td></tr>
          <tr><td><Term id="naiveBayes">Counting words (naive Bayes)</Term></td><td>{share(words)} right</td></tr>
        </tbody>
      </table>
      {hint ? <p role="note">{hint}</p> : null}
    </section>
  )
}

/** Will it fit, how long, and what to watch. Answers come from the preflight. */
export function EstimatePanel({ preflight, loading, error, memoryGb }: { preflight: Preflight | null; loading: boolean; error: string | null; memoryGb: number | null }) {
  const est = preflight?.estimate
  // The server's reading (it knows unified memory) first, then the monitor's; null when neither can tell.
  const totalGb = est?.gpu_total_gb ?? memoryGb
  return (
    <section className="panel train-estimate" aria-live="polite" aria-label="Estimate">
      <header>
        <h2>Estimate</h2>
        {loading ? <span className="muted">Updating…</span> : null}
      </header>
      {error ? <div className="banner">{error}</div> : null}
      {est ? (
        <>
          <div className="train-estimate-row">
            <div>
              <div className="k">Will it fit?</div>
              <div className="v">{est.fits == null ? 'Unknown' : est.fits ? 'Yes' : 'Probably not'}</div>
              <div className="s">{formatGb(est.memory_gb)} of {totalGb ?? '?'} GB</div>
            </div>
            {totalGb ? <Bar value={est.memory_gb} max={totalGb} tone={est.fits ? 'ok' : 'fail'} label={`Memory ${formatGb(est.memory_gb)} of ${totalGb} GB`} /> : null}
          </div>
          <div className="train-estimate-row">
            <div>
              <div className="k">Time</div>
              <div className="v">about {formatDuration(est.time_s)}</div>
              <div className="s">{est.time_basis === 'measured' ? 'Measured from your earlier runs' : 'A rough guess: no earlier run to measure from'}</div>
            </div>
          </div>
          <div className="train-estimate-row">
            <div>
              <div className="k"><Term id="effectiveBatch">Effective batch</Term></div>
              <div className="v">{formatCount(est.effective_batch)}</div>
              <div className="s">{formatCount(est.steps_per_epoch)} steps per epoch · {formatCount(est.total_steps)} in total</div>
            </div>
          </div>
        </>
      ) : error ? null : <p className="muted">Working out the estimate…</p>}
      {preflight ? <Warnings warnings={preflight.warnings} blockers={preflight.blockers} /> : null}
    </section>
  )
}
