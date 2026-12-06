import { formatMetric } from '../../lib/format'

export function Meter({
  actual,
  threshold,
  comparator = '>=',
  applied = true,
}: {
  actual: number | null | undefined
  threshold: number | null | undefined
  comparator?: string
  applied?: boolean
}) {
  if (!applied) {
    return (
      <div className="meter muted">
        <div className="meter-track" />
        <span>not applied</span>
      </div>
    )
  }
  const value = actual ?? 0
  const bar = threshold ?? 1
  const isMax = comparator.includes('<')
  const domain = Math.max(value, bar, isMax ? bar : 1) * (isMax ? 1.05 : 1) || 1
  const fill = Math.min(100, Math.max(0, (value / domain) * 100))
  const mark = bar != null ? Math.min(100, Math.max(0, (bar / domain) * 100)) : 0
  return (
    <div className="meter">
      <div className="meter-track">
        <div className="meter-fill" style={{ width: `${fill}%` }} />
        {bar != null ? <div className="meter-mark" style={{ left: `${mark}%` }} title={`bar ${threshold}`} /> : null}
      </div>
      <span className="mono">
        {formatMetric(actual)} {comparator} {threshold ?? '—'}
      </span>
    </div>
  )
}
