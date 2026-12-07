import type { RunReport } from '../../api'

/** Baseline and Ceiling runs never call a model, so speed and prompt do not apply. */
export function callsNoModel(report: RunReport | null): boolean {
  const runner = report?.meta?.runner ?? report?.metrics?.runner
  return runner === 'baseline' || runner === 'oracle'
}

const GENERATION_LABELS: Record<string, string> = {
  thinking: 'Thinking',
  temperature: 'Temperature',
  max_tokens: 'Max output tokens',
  top_p: 'Top-p',
  concurrency: 'Requests at once',
  frequency_penalty: 'Frequency penalty',
  presence_penalty: 'Presence penalty',
  seed: 'Seed',
}

const GENERATION_ORDER = Object.keys(GENERATION_LABELS)

export function generationRows(generation: Record<string, string | number | boolean | null>): Array<[string, string]> {
  const keys = Object.keys(generation).sort((a, b) => {
    const ia = GENERATION_ORDER.indexOf(a)
    const ib = GENERATION_ORDER.indexOf(b)
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib)
  })
  return keys
    .filter((key) => generation[key] != null)
    .map((key) => {
      const value = generation[key]
      const text = typeof value === 'boolean' ? (value ? 'On' : 'Off') : String(value)
      const label = GENERATION_LABELS[key] ?? key.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())
      return [label, text]
    })
}

