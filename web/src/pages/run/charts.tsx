// Small SVG charts for the run pages. No libraries; colours come from theme tokens in charts.css.
import { useState } from 'react'
import type { LatencyBucket } from '../../api'
import { formatAxis, formatMs } from '../../lib/format'
import { M, W, niceTicks } from './chartScale'



export function Axes({
  w = W,
  labelY,
  ticks,
  top,
  h,
  yLabel,
  xLabel,
  yFormat,
}: {
  w?: number
  labelY?: number
  ticks: number[]
  top: number
  h: number
  yLabel: string
  xLabel: string
  yFormat: (v: number) => string
}) {
  const inner = h - M.top - M.bottom
  return (
    <g className="ch-axes">
      {ticks.map((t) => {
        const y = M.top + inner - (t / top) * inner
        return (
          <g key={t}>
            <line className="ch-grid" x1={M.left} x2={w - M.right} y1={y} y2={y} />
            <text className="ch-tick" x={M.left - 6} y={y + 3.5} textAnchor="end">{yFormat(t)}</text>
          </g>
        )
      })}
      <text className="ch-label" x={(M.left + w - M.right) / 2} y={labelY ?? h - 4} textAnchor="middle">{xLabel}</text>
      <text className="ch-label" transform={`translate(11 ${M.top + inner / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
    </g>
  )
}

/** Latency per row, with the median and 95th percentile marked. */
export function LatencyLine({
  series,
  p50,
  p95,
  label,
}: {
  series: Array<[number, number]>
  p50: number | null
  p95: number | null
  label: string
}) {
  const [hover, setHover] = useState<number | null>(null)
  const h = 230
  if (series.length < 2) return <p className="muted">Not enough rows to chart.</p>
  const values = series.map((p) => p[1])
  const peak = Math.max(...values)
  // One outlier should not flatten the rest: cap the axis and say so.
  const cap = p95 && peak > p95 * 3 ? p95 * 2.2 : peak
  const { top, ticks } = niceTicks(Math.max(cap, p95 ?? 0))
  const xmax = series[series.length - 1][0] || 1
  const inner = { w: W - M.left - M.right, h: h - M.top - M.bottom }
  const x = (i: number) => M.left + (i / xmax) * inner.w
  const y = (v: number) => M.top + inner.h - (Math.min(v, top) / top) * inner.h
  const path = series.map(([i, v], k) => `${k ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')
  const clipped = series.filter(([, v]) => v > top)
  const active = hover == null ? null : series[hover]
  return (
    <div className="ch-wrap">
      <svg
        viewBox={`0 0 ${W} ${h}`}
        role="img"
        aria-label={`${label}. Median ${formatMs(p50)}, 95th percentile ${formatMs(p95)}, slowest ${formatMs(peak)}.`}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect()
          const px = ((event.clientX - box.left) / box.width) * W
          const rowIdx = ((px - M.left) / inner.w) * xmax
          let best = 0
          series.forEach(([i], k) => {
            if (Math.abs(i - rowIdx) < Math.abs(series[best][0] - rowIdx)) best = k
          })
          setHover(best)
        }}
      >
        <Axes ticks={ticks} top={top} h={h} yLabel="Latency (ms)" xLabel="Row" yFormat={formatAxis} />
        {[0, 0.5, 1].map((f) => (
          <text key={f} className="ch-tick" x={M.left + f * inner.w} y={h - M.bottom + 14} textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}>
            {formatAxis(Math.round(f * xmax))}
          </text>
        ))}
        {p50 != null ? (
          <g>
            <line className="ch-ref ch-p50" x1={M.left} x2={W - M.right} y1={y(p50)} y2={y(p50)} />
            <text className="ch-reftext" x={W - M.right - 2} y={y(p50) + 12} textAnchor="end">p50 {formatMs(p50)}</text>
          </g>
        ) : null}
        {p95 != null ? (
          <g>
            <line className="ch-ref ch-p95" x1={M.left} x2={W - M.right} y1={y(p95)} y2={y(p95)} />
            <text className="ch-reftext" x={W - M.right - 2} y={y(p95) - 4} textAnchor="end">p95 {formatMs(p95)}</text>
          </g>
        ) : null}
        <path className="ch-line" d={path} />
        {clipped.map(([i, v]) => (
          <g key={i}>
            <circle className="ch-clip" cx={x(i)} cy={M.top} r="4" />
            <text className="ch-reftext" x={x(i) < 200 ? x(i) + 8 : x(i) - 8} y={M.top + 4} textAnchor={x(i) < 200 ? 'start' : 'end'}>{formatMs(v)} (off scale)</text>
          </g>
        ))}
        {active ? (
          <g>
            <line className="ch-cross" x1={x(active[0])} x2={x(active[0])} y1={M.top} y2={M.top + inner.h} />
            <circle className="ch-dot" cx={x(active[0])} cy={y(active[1])} r="4" />
          </g>
        ) : null}
      </svg>
      <div className="ch-readout" aria-live="polite">
        {active ? `Row ${formatAxis(active[0])}: ${formatMs(active[1])}` : ' '}
      </div>
    </div>
  )
}

/** Mean latency for each size bucket, with the number of rows under each bar. */
export function BucketBars({ buckets, xLabel, label }: { buckets: LatencyBucket[]; xLabel: string; label: string }) {
  const h = 230
  const BW = 440
  if (!buckets.length) return <p className="muted">Not recorded for this run.</p>
  const { top, ticks } = niceTicks(Math.max(...buckets.map((b) => b.mean_ms)))
  const inner = { w: BW - M.left - M.right, h: h - M.top - M.bottom - 12 }
  const slot = inner.w / buckets.length
  const bar = Math.min(48, slot * 0.7)
  const summary = buckets.map((b) => `${formatAxis(b.lo)} to ${formatAxis(b.hi)}: ${formatMs(b.mean_ms)} over ${b.n} rows`).join('; ')
  return (
    <div className="ch-wrap ch-narrow">
      <svg viewBox={`0 0 ${BW} ${h + 10}`} role="img" aria-label={`${label}. ${summary}.`}>
        <Axes w={BW} labelY={h + 6} ticks={ticks} top={top} h={h - 12} yLabel="Mean latency (ms)" xLabel={xLabel} yFormat={formatAxis} />
        {buckets.map((b, i) => {
          const bh = (b.mean_ms / top) * inner.h
          const cx = M.left + slot * i + slot / 2
          return (
            <g key={`${b.lo}-${i}`}>
              <title>{`${formatAxis(b.lo)} to ${formatAxis(b.hi)}: ${formatMs(b.mean_ms)} mean, ${b.n} rows`}</title>
              <rect className="ch-bar" x={cx - bar / 2} y={M.top + inner.h - bh} width={bar} height={Math.max(bh, 1)} rx="3" />
              <text className="ch-tick" x={cx} y={M.top + inner.h + 13} textAnchor="middle">
                {formatAxis(b.lo)}–{formatAxis(b.hi)}
              </text>
              <text className="ch-tick ch-n" x={cx} y={M.top + inner.h + 25} textAnchor="middle">n {formatAxis(b.n)}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

/** GPU power over the run. */
export function PowerLine({ points }: { points: Array<[number, number, number | null]> }) {
  const h = 200
  if (points.length < 2) return null
  const tmax = points[points.length - 1][0] || 1
  const { top, ticks } = niceTicks(Math.max(...points.map((p) => p[1])))
  const inner = { w: W - M.left - M.right, h: h - M.top - M.bottom }
  const x = (t: number) => M.left + (t / tmax) * inner.w
  const y = (v: number) => M.top + inner.h - (v / top) * inner.h
  const path = points.map(([t, v], k) => `${k ? 'L' : 'M'}${x(t).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')
  const peak = Math.max(...points.map((p) => p[1]))
  return (
    <div className="ch-wrap">
      <svg viewBox={`0 0 ${W} ${h}`} role="img" aria-label={`GPU power over ${tmax.toFixed(0)} seconds, peaking at ${peak.toFixed(0)} watts.`}>
        <Axes ticks={ticks} top={top} h={h} yLabel="Power (W)" xLabel="Seconds into the run" yFormat={formatAxis} />
        {[0, 0.5, 1].map((f) => (
          <text key={f} className="ch-tick" x={M.left + f * inner.w} y={h - M.bottom + 14} textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}>
            {formatAxis(Math.round(f * tmax))}
          </text>
        ))}
        <path className="ch-line ch-power" d={path} />
      </svg>
    </div>
  )
}

export type Segment = { key: string; label: string; seconds: number; tone: 'model' | 'overhead' | 'load'; hint: string }

/** One stacked bar: where the seconds went. */
export function BreakdownBar({ segments }: { segments: Segment[] }) {
  const total = segments.reduce((sum, s) => sum + s.seconds, 0)
  if (!(total > 0)) return <p className="muted">No time recorded.</p>
  return (
    <div className="ch-break">
      <div className="ch-break-bar" role="img" aria-label={segments.map((s) => `${s.label} ${s.seconds.toFixed(1)} s`).join(', ')}>
        {segments.map((s) => (
          <div key={s.key} className={`ch-seg ch-seg-${s.tone}`} style={{ width: `${(s.seconds / total) * 100}%` }} title={s.hint} />
        ))}
      </div>
      <ul className="ch-legend">
        {segments.map((s) => (
          <li key={s.key} title={s.hint}>
            <i className={`ch-swatch ch-seg-${s.tone}`} />
            <span>{s.label}</span>
            <span className="mono">{s.seconds >= 10 ? s.seconds.toFixed(0) : s.seconds.toFixed(1)} s</span>
            <span className="muted">{((s.seconds / total) * 100).toFixed(0)}%</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
