import type { ArenaLog } from '../../api'
import { decisionMs, percent } from './util'

export type SeriesState = { count: number; current: number; results: ArenaLog[]; done: boolean; seed: number | null }

function aggregate(results: ArenaLog[]) {
  const scores = results.map((row) => row.score)
  const steps = results.reduce((sum, row) => sum + row.steps, 0)
  const invalid = results.reduce((sum, row) => sum + (row.unparsable_moves ?? 0) + (row.reversal_attempts ?? 0), 0)
  const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0)
  return {
    mean: mean(scores),
    best: scores.length ? Math.max(...scores) : 0,
    worst: scores.length ? Math.min(...scores) : 0,
    survival: mean(results.map((row) => row.survival_steps ?? row.steps)),
    latency: mean(results.map((row) => row.mean_decision_latency_ms ?? 0)),
    invalid: steps ? invalid / steps : 0,
  }
}

/** One bar per match, height = score. Hover a bar for its seed and score. */
function ScoreBars({ results, count, onPick }: { results: ArenaLog[]; count: number; onPick: (row: ArenaLog) => void }) {
  const top = Math.max(1, ...results.map((row) => row.score))
  const slots = Array.from({ length: count }, (_, index) => results[index])
  return (
    <div className="arena-bars" role="img" aria-label={`Scores: ${results.map((row) => row.score).join(', ')}`}>
      {slots.map((row, index) =>
        row ? (
          <button
            key={row.match_id}
            type="button"
            className="arena-bar"
            title={`Match ${index + 1} · seed ${row.seed} · score ${row.score}. Click to replay.`}
            onClick={() => onPick(row)}
          >
            <span style={{ height: `${Math.max(4, (row.score / top) * 100)}%` }} />
          </button>
        ) : (
          <span key={`empty-${index}`} className="arena-bar pending" />
        ),
      )}
    </div>
  )
}

export function SeriesResult({ series, onReplay }: { series: SeriesState; onReplay: (row: ArenaLog) => void }) {
  const stats = aggregate(series.results)
  const played = series.results.length
  return (
    <div className="arena-series" data-testid="arena-series">
      <div className="arena-series-head">
        <strong>{series.done ? 'Series' : `Match ${Math.min(series.current + 1, series.count)} of ${series.count}`}</strong>
        <span className="muted">
          {played}/{series.count} played{series.seed != null ? ` · seeds ${series.seed}–${series.seed + series.count - 1}` : ''}
        </span>
      </div>
      {played ? (
        <>
          <div className="arena-summary">
            <div><span>Mean score</span><strong>{stats.mean.toFixed(1)}</strong></div>
            <div><span>Best / worst</span><strong>{stats.best} / {stats.worst}</strong></div>
            <div><span>Survival</span><strong>{Math.round(stats.survival)} moves</strong></div>
            <div><span>Per move</span><strong>{decisionMs(stats.latency)}</strong></div>
            <div><span>Invalid moves</span><strong>{percent(stats.invalid)}</strong></div>
            <div><span>Matches</span><strong>{played}</strong></div>
          </div>
          <ScoreBars results={series.results} count={series.count} onPick={onReplay} />
        </>
      ) : null}
    </div>
  )
}
