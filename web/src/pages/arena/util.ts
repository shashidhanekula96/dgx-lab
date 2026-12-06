import type { LiveModel } from '../../api'
import { formatMs } from '../../lib/format'

/** Two points per level, starting at level 1. */
export const levelOf = (score: number) => 1 + Math.floor(score / 2)

export const percent = (value: number | undefined | null) =>
  value == null || Number.isNaN(value) ? '—' : `${Math.round(value * 100)}%`

/** Zero latency means "not measured" (scripted players), so show a dash. */
export const decisionMs = (value: number | undefined | null) => (value ? formatMs(value) : '—')

const END_LABEL: Record<string, string> = {
  wall: 'Hit a wall',
  body: 'Hit itself',
  starved: 'Starved',
  stopped: 'Stopped',
  won: 'Filled the board',
}

export const endLabel = (reason: string | undefined) => (reason ? END_LABEL[reason] ?? reason : '—')

/** "default" or "edited · 3f2a1c". Older matches have no sha and ran the defaults. */
export function rulesLabel(sha: string | null | undefined, edited: boolean | undefined) {
  return edited && sha ? `edited · ${sha.slice(0, 6)}` : 'default'
}

export const isControl = (model: LiveModel | undefined) => model?.interface === 'control'

export const randomSeed = () => Math.floor(Math.random() * 1_000_000)

export const SPEEDS = [0.5, 1, 2, 4] as const
export type Speed = (typeof SPEEDS)[number]
