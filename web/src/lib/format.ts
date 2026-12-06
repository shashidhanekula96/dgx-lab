const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const DASH = '—'

const missing = (value: number | null | undefined): value is null | undefined => value == null || Number.isNaN(value)

/** A metric value: 3 decimals, or a dash. */
export function formatMetric(value: number | null | undefined, digits = 3): string {
  return missing(value) ? DASH : value.toFixed(digits)
}

/** "accuracy 0.719". Latency metrics read as milliseconds. */
export function formatScore(metric: string | null | undefined, value: number | null | undefined): string {
  if (missing(value)) return DASH
  const text = metric?.endsWith('_ms') ? formatMs(value) : formatMetric(value)
  return metric ? `${metric.replaceAll('_', ' ')} ${text}` : text
}

export function formatMs(ms: number | null | undefined): string {
  if (missing(ms)) return DASH
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`
}

export function formatDuration(seconds: number | null | undefined): string {
  if (missing(seconds)) return DASH
  const whole = Math.max(0, Math.round(seconds))
  const hours = Math.floor(whole / 3600)
  const minutes = Math.floor((whole % 3600) / 60)
  const secs = whole % 60
  if (hours) return `${hours}h ${minutes}m`
  if (minutes) return `${minutes}m ${secs}s`
  return `${secs}s`
}

/** Row limit for display: null means every row. */
export function formatRows(limit: number | null | undefined): string {
  return limit == null ? 'All' : limit.toLocaleString()
}

export function formatCount(value: number | null | undefined): string {
  return missing(value) ? DASH : value.toLocaleString()
}

export function formatGb(gb: number | null | undefined): string {
  return missing(gb) ? DASH : `${gb.toFixed(gb < 10 ? 1 : 0)} GB`
}

export function formatStamp(value: string | undefined): string {
  if (!value) return DASH
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}

/** "Oct 2, 17:18" from a run id such as 20261002T171823Z-3f35e0fb. */
export function runLabel(id: string): string {
  const match = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})/.exec(id)
  if (!match) return id
  const month = MONTHS[Number(match[2]) - 1] ?? match[2]
  return `${month} ${Number(match[3])}, ${match[4]}:${match[5]}`
}

/** Milliseconds between two ISO stamps, or null. */
export function wallMs(started?: string, finished?: string): number | null {
  if (!started || !finished) return null
  const ms = Date.parse(finished) - Date.parse(started)
  return Number.isFinite(ms) && ms >= 0 ? ms : null
}

export function clip(text: string, limit = 80): string {
  const compact = text.replace(/\s+/g, ' ').trim()
  return compact.length > limit ? `${compact.slice(0, limit)}…` : compact
}

/** The row-specific part of a prompt: the last paragraph, after the shared instruction. */
export function promptBody(text: string): string {
  const parts = text.split(/\n\s*\n/).filter((part) => part.trim())
  return parts.length > 1 ? parts[parts.length - 1] : text
}

/** Axis and tooltip numbers: whole numbers stay whole. */
export function formatAxis(value: number): string {
  if (Number.isInteger(value) || Math.abs(value) >= 100) return Math.round(value).toLocaleString()
  return value.toFixed(Math.abs(value) >= 10 ? 1 : 2)
}

export function gpuLine(
  gpu: { mem_used_mib?: number | null; mem_total_mib?: number | null; util_pct?: number | null; power_w?: number | null; name?: string } | undefined,
  error?: string,
): string {
  if (!gpu) return error ?? 'Not recorded'
  const mem = gpu.mem_used_mib != null && gpu.mem_total_mib != null ? `${gpu.mem_used_mib}/${gpu.mem_total_mib} MiB` : 'memory n/a'
  return `${gpu.name ?? 'GPU'} · ${gpu.util_pct ?? DASH}% · ${mem} · ${gpu.power_w ?? DASH} W`
}

export function huggingfaceUrl(source: string | undefined): string | null {
  if (!source?.startsWith('hf:')) return null
  return `https://huggingface.co/datasets/${source.slice(3)}`
}
