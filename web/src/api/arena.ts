// Owned by the Arena work. Import helpers from './core'.
import { api, apiUrl, errorDetail, json, type BoardState, type TranscriptStep } from './core'

export type ArenaInterface = 'chat' | 'choice' | 'control'
export type ObservationFormat = 'structured' | 'screen'

export type LiveModel = {
  id: string
  name: string
  engine: string
  alignment?: string
  interface: ArenaInterface
  served_name?: string
  serving?: boolean
  readiness_reason?: string | null
  expected_runner?: string
  gpu_blocker?: string | null
  runtime?: { device?: string; requested_device?: string; fallback_reason?: string | null } | null
}

export type PlaySettingValues = {
  thinking?: boolean | null
  temperature?: number | null
  max_tokens?: number | null
  observation_format?: ObservationFormat
}

export type ArenaLog = {
  schema: number
  ts: string
  match_id: string
  model_id: string
  interface: ArenaInterface
  seed: number
  end_reason: 'wall' | 'body' | 'starved' | 'stopped' | 'won'
  score: number
  level?: number
  levels_cleared?: number
  length: number
  steps: number
  survival_steps?: number
  episode_return: number
  unparsable_moves: number
  reversal_attempts: number
  faults: number
  legal_action_rate: number
  mean_decision_latency_ms: number
  p50_decision_latency_ms: number
  p95_decision_latency_ms: number
  tokens_per_second: number
  completion_tokens: number | null
  prompt_tokens: number | null
  rules_sha?: string | null
  rules_edited?: boolean
  settings?: PlaySettingValues
  settings_label?: string
  inference_device?: string
  runtime_warning?: string | null
  series_id?: string
}

export type ArenaBrief = {
  game: 'snake'
  state: BoardState
  interface: ArenaInterface
  rules: string
  board: string
  observation?: string
}

export type ArenaLeaderRow = {
  model_id: string
  interface: ArenaInterface
  rules_sha?: string | null
  rules_edited?: boolean
  settings_labels?: string[]
  matches: number
  best_score: number
  mean_score: number
  best_level: number
  mean_level: number
  mean_steps: number
  mean_survival_steps?: number
  mean_legal_action_rate: number
  unparsable_rate: number
  invalid_move_rate?: number
  mean_decision_latency_ms?: number
  p50_decision_latency_ms: number
  p95_decision_latency_ms: number
  last_ts?: string
}

export type ArenaRules = {
  game: 'snake'
  rules: string
  default: string
  edited: boolean
  sha: string
  max_chars?: number
  interface?: ArenaInterface
  updated_at?: string | null
}

export type PlaySettings = {
  model_id: string
  interface: ArenaInterface
  play: PlaySettingValues
  fields: Array<keyof PlaySettingValues>
  observation_formats: ObservationFormat[]
  defaults: { temperature: number; max_tokens: number; observation_format: ObservationFormat }
  settings_label: string
}

export type SeriesSummary = {
  matches: number
  seed: number | null
  scores: number[]
  seeds: number[]
  match_ids: string[]
  mean_score: number
  best_score: number
  worst_score: number
  mean_survival_steps: number
  mean_decision_latency_ms: number
  invalid_move_rate: number
  best_level: number
}

export type MatchTrace = { match: ArenaLog; frames: TranscriptStep[] }

type ArenaEvent = {
  type: 'step' | 'done' | 'error' | 'match_start' | 'match_done' | 'series_done'
  index?: number
  count?: number
  seed?: number
  step?: TranscriptStep
  result?: ArenaLog
  summary?: SeriesSummary
  detail?: string
}

export const getArenaModels = () => api<{ token_set: boolean; models: LiveModel[] }>('/api/arenas/models')

export const getArenaBrief = (modelId = '') =>
  api<ArenaBrief>(`/api/arenas/brief${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''}`)

export const getArenaLogs = () => api<{ logs: ArenaLog[] }>('/api/arenas/logs')

export const getArenaLeaderboard = () => api<{ game: 'snake'; rows: ArenaLeaderRow[] }>('/api/arenas/leaderboard')

export const getArenaMatches = (limit = 200, modelId = '') => {
  const params = new URLSearchParams({ limit: String(limit) })
  if (modelId) params.set('model_id', modelId)
  return api<{ matches: ArenaLog[] }>(`/api/arenas/matches?${params}`)
}

export const getArenaMatch = (matchId: string) => api<MatchTrace>(`/api/arenas/matches/${encodeURIComponent(matchId)}`)

export const getArenaRules = (modelId = '') =>
  api<ArenaRules>(`/api/arenas/rules${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''}`)

export const saveArenaRules = (rules: string) => api<ArenaRules>('/api/arenas/rules', json('PUT', { rules }))

export const resetArenaRules = () => api<ArenaRules>('/api/arenas/rules', { method: 'DELETE' })

export const getPlaySettings = (modelId: string) =>
  api<PlaySettings>(`/api/arenas/models/${encodeURIComponent(modelId)}/play`)

export const savePlaySettings = (modelId: string, play: PlaySettingValues) =>
  api<PlaySettings>(`/api/arenas/models/${encodeURIComponent(modelId)}/play`, json('PUT', play))

/** POST a body and hand every NDJSON event to `onEvent`. An `error` event throws. */
async function streamEvents(path: string, body: unknown, onEvent: (event: ArenaEvent) => void, signal?: AbortSignal) {
  const res = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { Accept: 'application/x-ndjson', 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok) {
    const text = await res.text()
    throw errorDetail(new Error(text || `${res.status} ${res.statusText}`))
  }
  const reader = res.body?.getReader()
  if (!reader) throw new Error('The match stream is missing')
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const chunk = await reader.read()
    if (chunk.done) break
    buffer += decoder.decode(chunk.value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const line of lines) {
      if (!line.trim()) continue
      const event = JSON.parse(line) as ArenaEvent
      if (event.type === 'error') throw new Error(event.detail || 'The match failed')
      onEvent(event)
    }
  }
}

export async function playLive(
  body: { model_id: string; seed?: number | null },
  onStep: (step: TranscriptStep) => void,
  signal?: AbortSignal,
) {
  let result: ArenaLog | null = null
  await streamEvents('/api/arenas/match', body, (event) => {
    if (event.type === 'step' && event.step) onStep(event.step)
    if (event.type === 'done' && event.result) result = event.result
  }, signal)
  if (!result) throw new Error('The match ended without a log line')
  return result as ArenaLog
}

export type SeriesHandlers = {
  onMatchStart: (index: number, seed: number) => void
  onStep: (step: TranscriptStep) => void
  onMatchDone: (result: ArenaLog) => void
}

/** Play `count` matches; match i uses seed + i. Resolves with the aggregate. */
export async function playSeries(
  body: { model_id: string; count: number; seed?: number | null },
  handlers: SeriesHandlers,
  signal?: AbortSignal,
) {
  let summary: SeriesSummary | null = null
  await streamEvents('/api/arenas/series', body, (event) => {
    if (event.type === 'match_start') handlers.onMatchStart(event.index ?? 0, event.seed ?? 0)
    if (event.type === 'step' && event.step) handlers.onStep(event.step)
    if (event.type === 'match_done' && event.result) handlers.onMatchDone(event.result)
    if (event.type === 'series_done' && event.summary) summary = event.summary
  }, signal)
  if (!summary) throw new Error('The series ended without a summary')
  return summary as SeriesSummary
}
