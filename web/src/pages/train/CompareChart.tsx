import { useState } from 'react'
import { formatAxis, formatMetric } from '../../lib/format'
import { Axes } from '../run/charts'
import { M, W, niceTicks } from '../run/chartScale'

type Point = [number, number]
export type CompareSeries = { id: string; name: string; color: number; points: Point[] }

/** One line per run over the step number, one colour each, with the values at the step under the pointer. */
export function CompareChart({ series, yLabel, label, dots = false }: { series: CompareSeries[]; yLabel: string; label: string; dots?: boolean }) {
  const [hover, setHover] = useState<number | null>(null)
  const clean = series.map((item) => ({ ...item, points: item.points.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y)) }))
  const all = clean.flatMap((item) => item.points)
  if (all.length < 2) return <p className="muted">Waiting for the first steps…</p>
  const height = 240
  const top = niceTicks(Math.max(...all.map(([, y]) => y), 0))
  const xTop = Math.max(...all.map(([x]) => x), 1)
  const inner = { w: W - M.left - M.right, h: height - M.top - M.bottom }
  const x = (v: number) => M.left + (v / xTop) * inner.w
  const y = (v: number) => M.top + inner.h - (Math.min(v, top.top) / top.top) * inner.h
  const path = (points: Point[]) => points.map(([px, py], k) => `${k ? 'L' : 'M'}${x(px).toFixed(1)} ${y(py).toFixed(1)}`).join(' ')
  const near = (points: Point[], at: number) => points.reduce<Point | null>((best, item) => (best == null || Math.abs(item[0] - at) < Math.abs(best[0] - at) ? item : best), null)
  const readout = hover == null ? [] : clean.flatMap((item) => {
    const hit = near(item.points, hover)
    return hit ? [{ item, hit }] : []
  })
  const shown = readout[0]?.hit[0] ?? hover
  return (
    <figure className="ch-wrap">
      <svg
        viewBox={`0 0 ${W} ${height}`}
        role="img"
        aria-label={label}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect()
          const px = ((event.clientX - rect.left) / rect.width) * W
          setHover(Math.min(xTop, Math.max(0, ((px - M.left) / inner.w) * xTop)))
        }}
      >
        <Axes ticks={top.ticks} top={top.top} h={height} yLabel={yLabel} xLabel="Step" yFormat={(v) => formatMetric(v, v < 1 ? 2 : 1)} />
        {[0, 0.5, 1].map((f) => (
          <text key={f} className="ch-tick" x={M.left + f * inner.w} y={height - M.bottom + 14} textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}>
            {formatAxis(Math.round(f * xTop))}
          </text>
        ))}
        {clean.map((item) => (
          <g key={item.id} className={`train-line c${item.color}`}>
            <path className="ch-line" d={path(item.points)} />
            {dots ? item.points.map(([px, py]) => <circle key={px} className="train-dot" cx={x(px)} cy={y(py)} r="3" />) : null}
          </g>
        ))}
        {readout.length ? <line className="ch-cross" x1={x(shown ?? 0)} x2={x(shown ?? 0)} y1={M.top} y2={M.top + inner.h} /> : null}
      </svg>
      <div className="ch-readout" aria-live="polite">
        {readout.length ? `Step ${formatAxis(Math.round(shown ?? 0))}: ${readout.map(({ item, hit }) => `${item.name} ${formatMetric(hit[1])}`).join(' · ')}` : ' '}
      </div>
      <figcaption className="ch-legend-row">
        {clean.map((item) => (
          <span key={item.id}><i className={`train-swatch c${item.color}`} />{item.name}</span>
        ))}
      </figcaption>
    </figure>
  )
}
