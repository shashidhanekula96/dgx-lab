import { formatAxis } from '../../lib/format'
import type { HistBin } from '../../api'

export function Histogram({
  bins,
  markers,
  label,
}: {
  bins: HistBin[]
  markers?: Array<{ value: number | null | undefined; label: string }>
  label?: string
}) {
  if (!bins.length) {
    return <p className="muted">{label ? `${label}: no values` : 'No values'}</p>
  }
  const peak = Math.max(...bins.map((bin) => bin.n), 1)
  const lo = bins[0].lo
  const hi = bins[bins.length - 1].hi
  const span = hi - lo
  return (
    <div className="hist">
      {label ? <div className="hist-label">{label}</div> : null}
      <div className="hist-plot">
        {bins.map((bin, index) => (
          <div
            key={`${bin.lo}-${index}`}
            className="hist-bar"
            style={{ height: `${(bin.n / peak) * 100}%` }}
            title={`${formatAxis(bin.lo)}–${formatAxis(bin.hi)}: ${bin.n}`}
          />
        ))}
        {(markers ?? []).map((mark) => {
          if (mark.value == null) return null
          const left = span > 0 ? ((mark.value - lo) / span) * 100 : 50
          if (left < 0 || left > 100) return null
          return (
            <div key={mark.label} className={`hist-tick hist-tick-${mark.label.toLowerCase()}`} style={{ left: `${left}%` }}>
              <span>{mark.label}</span>
            </div>
          )
        })}
      </div>
      <div className="hist-axis">
        <span className="mono">{formatAxis(lo)}</span>
        <span className="mono">{formatAxis(hi)}</span>
      </div>
    </div>
  )
}
