import { getExperimentCurve, type CurvePoint, type LearningCurve } from '../../api'
import { Term } from '../../components/Term'
import { usePoll } from '../../hooks/usePoll'
import { formatAxis, formatDuration, formatMetric } from '../../lib/format'
import { Axes } from '../run/charts'
import { M, W, niceTicks } from '../run/chartScale'

const scoreOf = (point: CurvePoint, score: LearningCurve['score']) => (score === 'test' ? point.test_score : point.val_score)

/** Score against the number of training rows, one dot per finished run. */
export function CurveChart({ points, score }: { points: CurvePoint[]; score: LearningCurve['score'] }) {
  const shown = points.flatMap((point) => {
    const value = scoreOf(point, score)
    return value != null && Number.isFinite(value) ? [{ rows: point.rows, value }] : []
  })
  if (shown.length < 1) return <p className="muted">The chart appears when the first run finishes.</p>
  const height = 240
  const { top, ticks } = niceTicks(Math.max(...shown.map((item) => item.value)))
  const xTop = Math.max(...shown.map((item) => item.rows), 1)
  const inner = { w: W - M.left - M.right, h: height - M.top - M.bottom }
  const x = (rows: number) => M.left + (rows / xTop) * inner.w
  const y = (value: number) => M.top + inner.h - (Math.min(value, top) / top) * inner.h
  const path = shown.map((item, k) => `${k ? 'L' : 'M'}${x(item.rows).toFixed(1)} ${y(item.value).toFixed(1)}`).join(' ')
  const name = score === 'test' ? 'Test score' : 'Validation score'
  const label = `${name} against rows learned from: ${shown.map((item) => `${item.rows.toLocaleString()} rows ${formatMetric(item.value)}`).join(', ')}`
  return (
    <figure className="ch-wrap">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label}>
        <Axes ticks={ticks} top={top} h={height} yLabel={name} xLabel="Rows learned from" yFormat={(v) => formatMetric(v, 2)} />
        {shown.map((item, k) => (
          <text key={item.rows} className="ch-tick" x={x(item.rows)} y={height - M.bottom + 14} textAnchor={k === shown.length - 1 ? 'end' : 'middle'}>{formatAxis(item.rows)}</text>
        ))}
        <g className="train-line c1">
          <path className="ch-line" d={path} />
          {shown.map((item) => <circle key={item.rows} className="train-dot" cx={x(item.rows)} cy={y(item.value)} r="4" />)}
        </g>
      </svg>
      <figcaption className="ch-legend-row"><span><i className="train-swatch c1" />{name}</span></figcaption>
    </figure>
  )
}

/** The learning-curve panel of an experiment: the chart, the verdict and the numbers behind it. */
export function CurvePanel({ id }: { id: string }) {
  const { data } = usePoll<LearningCurve>(() => getExperimentCurve(id), 5000)
  return (
    <section className="panel train-card table-scroll" aria-label="Learning curve">
      <h2><Term id="learningCurve">Learning curve</Term></h2>
      {!data || data.points.length === 0 ? (
        <p className="muted">The curve appears as runs finish.</p>
      ) : (
        <>
          <p className="train-curve-verdict" role="status">{data.verdict} <Term id="diminishingReturns">How is this decided?</Term></p>
          <CurveChart points={data.points} score={data.score} />
          <table>
            <thead>
              <tr><th>Share</th><th>Rows</th><th>Validation score</th><th>Test score</th><th>Time</th></tr>
            </thead>
            <tbody>
              {data.points.map((point) => (
                <tr key={point.run_id}>
                  <td>{`${Math.round(point.fraction * 1000) / 10}%`}</td>
                  <td>{point.rows.toLocaleString()}</td>
                  <td>{formatMetric(point.val_score)}</td>
                  <td>{formatMetric(point.test_score)}</td>
                  <td><span className="train-nowrap">{formatDuration(point.seconds)}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </section>
  )
}
