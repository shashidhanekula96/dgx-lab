import type { Recipe, TrainSummary } from '../../api'
import { formatCount } from '../../lib/format'
import { numberText } from './fields'

export function formatEnergy(joules: number | null | undefined): string {
  if (joules == null) return '—'
  const wh = joules / 3600
  return wh >= 1000 ? `${(wh / 1000).toFixed(2)} kWh` : `${wh.toFixed(wh < 10 ? 1 : 0)} Wh`
}

export function formatDisk(mb: number | null | undefined): string {
  if (mb == null) return '—'
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`
}

/** Any setting value as people read it. */
export function showValue(value: unknown): string {
  if (value === undefined || value === null) return '—'
  if (typeof value === 'boolean') return value ? 'On' : 'Off'
  if (typeof value === 'number') return numberText(value)
  if (Array.isArray(value)) return value.join(', ')
  if (typeof value === 'object') return Object.entries(value as Record<string, unknown>).map(([key, each]) => `${key.replaceAll('_', ' ')} ${showValue(each)}`).join(', ')
  return String(value).replaceAll('_', ' ')
}

/** The run with the lowest best validation loss, if any run has one. */
export function bestRun(runs: TrainSummary[]): TrainSummary | null {
  let best: TrainSummary | null = null
  for (const run of runs) {
    const loss = run.best?.val_loss
    if (loss == null) continue
    if (!best || loss < (best.best?.val_loss ?? Infinity)) best = run
  }
  return best
}

/** What a recipe does, one plain line per setting that is not the default. */
export function recipeLines(recipe: Recipe | undefined): string[] {
  const r = recipe ?? {}
  const out: string[] = []
  if (r.drop_empty) out.push('Empty rows dropped')
  if (r.min_chars) out.push(`Rows under ${formatCount(r.min_chars)} characters dropped`)
  if (r.tidy_whitespace) out.push('Whitespace tidied')
  if (r.too_long === 'drop') out.push('Rows over the maximum length dropped')
  if (r.duplicates === 'one') out.push('Exact duplicates: one copy kept')
  if (r.duplicates === 'cap') out.push(`Exact duplicates: at most ${r.max_copies ?? 2} copies kept`)
  if (r.near_duplicates === 'one') out.push('Near-duplicates: one row per group kept')
  if (r.conflicts === 'drop') out.push('Conflicting labels: all rows of those prompts dropped')
  if (r.conflicts === 'majority') out.push('Conflicting labels: the most common label kept')
  if (r.overlap === 'drop_from_train') out.push('Prompts that also appear in Test or Gold removed from training')
  if (r.balance === 'cap') out.push(`Large classes capped at ${r.balance_ratio ?? 3} times the smallest`)
  if (r.balance === 'oversample') out.push(`Small classes raised, up to ${r.balance_ratio ?? 3} times`)
  return out
}
