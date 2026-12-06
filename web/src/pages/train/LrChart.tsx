import { formatMetric } from '../../lib/format'
import { lrText } from './lrMath'
import { Axes } from '../run/charts'
import { M, W, niceTicks } from '../run/chartScale'

/** Loss against learning rate on a log axis, with the suggested value marked. */
export function LrChart({ curve, suggested }: { curve: Array<[number, number]>; suggested: number | null }) {
  const points = curve.filter(([lr, loss]) => lr > 0 && Number.isFinite(lr) && Number.isFinite(loss))
  if (points.length < 2) return <p className="muted">Not enough points to draw a curve.</p>
  const height = 240
  const logs = points.map(([lr]) => Math.log10(lr))
  const lo = Math.min(...logs)
  const hi = Math.max(...logs)
  const span = hi - lo || 1
  const sorted = points.map(([, loss]) => loss).sort((a, b) => a - b)
  const median = sorted[Math.floor(sorted.length / 2)]
  const cap = Math.min(sorted[sorted.length - 1], Math.max(median * 2, sorted[0] * 1.5))
  const { top, ticks } = niceTicks(cap)
  const inner = { w: W - M.left - M.right, h: height - M.top - M.bottom }
  const x = (lr: number) => M.left + ((Math.log10(lr) - lo) / span) * inner.w
  const y = (loss: number) => M.top + inner.h - (Math.min(loss, top) / top) * inner.h
  const path = points.map(([lr, loss], k) => `${k ? 'L' : 'M'}${x(lr).toFixed(1)} ${y(loss).toFixed(1)}`).join(' ')
  const decades: number[] = []
  for (let d = Math.ceil(lo); d <= Math.floor(hi); d++) decades.push(d)
  const mark = suggested && suggested > 0 ? points.reduce((best, item) => (Math.abs(Math.log10(item[0]) - Math.log10(suggested)) < Math.abs(Math.log10(best[0]) - Math.log10(suggested)) ? item : best)) : null
  const markX = suggested && suggested > 0 ? x(suggested) : null
  const left = markX != null && markX < W / 2
  return (
    <figure className="ch-wrap">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`Loss against learning rate${suggested ? `, suggested ${lrText(suggested)}` : ''}`}>
        <Axes ticks={ticks} top={top} h={height} yLabel="Loss" xLabel="Learning rate (log scale)" yFormat={(v) => formatMetric(v, v < 1 ? 2 : 1)} />
        {decades.map((d) => (
          <g key={d}>
            <line className="ch-grid" x1={x(10 ** d)} x2={x(10 ** d)} y1={M.top} y2={M.top + inner.h} />
            <text className="ch-tick" x={x(10 ** d)} y={height - M.bottom + 14} textAnchor="middle">{`1e${String(d).replace('-', '−')}`}</text>
          </g>
        ))}
        <path className="ch-line ch-train" d={path} />
        {markX != null && mark ? (
          <g className="ch-suggest">
            <line className="ch-ref" x1={markX} x2={markX} y1={M.top} y2={M.top + inner.h} />
            <circle className="ch-best" cx={markX} cy={y(mark[1])} r="6" />
            <text className="ch-reftext" x={left ? markX + 8 : markX - 8} y={M.top + 12} textAnchor={left ? 'start' : 'end'}>{`suggested ${lrText(suggested as number)}`}</text>
          </g>
        ) : null}
      </svg>
    </figure>
  )
}
