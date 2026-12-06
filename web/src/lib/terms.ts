import { errorDetail } from '../api/core'

/** The one UI word for each lab concept. Use these labels; never show the internal names. */
export const TERMS = {
  scorer: 'Scorer',
  rows: 'Rows',
  task: 'Task',
  dataset: 'Dataset',
  model: 'Model',
  score: 'Score',
  batch: 'Batch',
  split: 'Split',
  mode: 'Mode',
} as const

export const SPLITS = ['gold', 'test', 'train'] as const
export type Split = (typeof SPLITS)[number]
export const SPLIT_HINT = 'gold: held-out rows for final scores · test: for tuning prompts and settings · train: for fine-tuning only'

/** Row limits offered everywhere. null means every row. */
export const ROW_OPTIONS: Array<number | null> = [20, 100, 500, 1000, null]

/** Mode replaces the runner: the model card decides endpoint vs decision. */
export const MODES = [
  { id: 'model', label: 'Model', runner: undefined },
  { id: 'oracle', label: 'Perfect answers (ceiling)', runner: 'oracle' },
  { id: 'baseline', label: 'Simple baseline (floor)', runner: 'baseline' },
] as const
export type Mode = (typeof MODES)[number]['id']

export function modeLabel(runner: string | null | undefined): string {
  if (runner === 'oracle') return 'Perfect answers'
  if (runner === 'baseline') return 'Baseline'
  return 'Model'
}

/** "all" or a positive integer from a query string or select value. undefined when absent or invalid. */
export function parseRows(value: string | null | undefined): number | null | undefined {
  if (value == null || value === '') return undefined
  if (value === 'all') return null
  const n = Number(value)
  return Number.isInteger(n) && n > 0 ? n : undefined
}

export function rowsParam(rows: number | null): string {
  return rows == null ? 'all' : String(rows)
}

/** A readable message from any thrown value, with FastAPI's {"detail": ...} unwrapped. */
export function errorMessage(err: unknown): string {
  return errorDetail(err).message
}
