import { formatAxis } from '../../lib/format'
import { Axes } from '../run/charts'
import { M, W, niceTicks } from '../run/chartScale'

type Point = [number, number]
export type Line = { name: string; points: Point[]; kind: 'train' | 'power' | 'plain' }

const finite = (points: Point[]) => points.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y))

/** Lines over the step number, optional validation points, and a ring on the best one. */
export function TrainLineChart({
  lines,
  evals = [],
  evalName = 'Validation',
  best,
  yLabel,
  yFormat = formatAxis,
  label,
  xMax,
  height = 220,
}: {
  lines: Line[]
  evals?: Point[]
  evalName?: string
  best?: Point | null
  yLabel: string
  yFormat?: (value: number) => string
  label: string
  xMax?: number
  height?: number
}) {
  const clean = lines.map((line) => ({ ...line, points: finite(line.points) }))
  const dots = finite(evals)
  const all = [...clean.flatMap((line) => line.points), ...dots]
  if (all.length < 2) return <p className="muted">Waiting for the first steps…</p>
  const top = niceTicks(Math.max(...all.map(([, y]) => y), 0))
  const xTop = xMax && xMax > 0 ? xMax : Math.max(...all.map(([x]) => x), 1)
  const inner = { w: W - M.left - M.right, h: height - M.top - M.bottom }
  const x = (v: number) => M.left + (v / xTop) * inner.w
  const y = (v: number) => M.top + inner.h - (Math.min(v, top.top) / top.top) * inner.h
  const path = (points: Point[]) => points.map(([px, py], k) => `${k ? 'L' : 'M'}${x(px).toFixed(1)} ${y(py).toFixed(1)}`).join(' ')
  return (
    <figure className="ch-wrap">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label}>
        <Axes ticks={top.ticks} top={top.top} h={height} yLabel={yLabel} xLabel="Step" yFormat={yFormat} />
        {[0, 0.5, 1].map((f) => (
          <text key={f} className="ch-tick" x={M.left + f * inner.w} y={height - M.bottom + 14} textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}>
            {formatAxis(Math.round(f * xTop))}
          </text>
        ))}
        {clean.map((line) => (
          <path key={line.name} className={`ch-line ch-${line.kind}`} d={path(line.points)} />
        ))}
        {dots.length > 1 ? <path className="ch-line ch-val-line" d={path(dots)} /> : null}
        {dots.map(([px, py]) => (
          <rect key={px} className="ch-val" x={x(px) - 3.5} y={y(py) - 3.5} width="7" height="7" transform={`rotate(45 ${x(px)} ${y(py)})`}>
            <title>{`${evalName} at step ${formatAxis(px)}: ${yFormat(py)}`}</title>
          </rect>
        ))}
        {best ? <circle className="ch-best" cx={x(best[0])} cy={y(best[1])} r="8" /> : null}
      </svg>
      <figcaption className="ch-legend-row">
        {clean.map((line) => (
          <span key={line.name}><i className={`ch-swatch ch-sw-${line.kind}`} />{line.name}</span>
        ))}
        {dots.length ? <span><i className="ch-swatch ch-sw-val" />{evalName}</span> : null}
        {best ? <span><i className="ch-swatch ch-sw-best" />Best</span> : null}
      </figcaption>
    </figure>
  )
}
