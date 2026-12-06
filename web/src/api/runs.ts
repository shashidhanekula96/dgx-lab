// Run detail payload: settings, timing, energy and quality for one run.
import { api, type CaseRow, type RunMeta } from './core'

export type RunModelInfo = {
  id: string
  name: string
  engine: string
  reasoning: boolean
  params_b: number | null
  served_name: string | null
  revision: string | null
  image: string | null
}

export type RequestMessage = { role: string; content: string }

export type RunSettings = {
  model: RunModelInfo
  generation: Record<string, string | number | boolean | null>
  system_prompt: string
  prompt: { id: string; task?: string; system?: string; user?: string; changed_since_run?: boolean } | null
  request_example: { messages: RequestMessage[]; params: Record<string, unknown> } | null
  scorer: { id: string; name: string; description: string; primary: string; definitions: Record<string, string> }
  dataset: { id: string; task: string; split: string; rows: number; sha256: string }
}

export type LatencyBucket = { lo: number; hi: number; n: number; mean_ms: number }

export type SlowRow = {
  id: string
  latency_ms: number
  prompt_tokens: number | null
  completion_tokens: number | null
  ok: boolean
  prompt: string
}

export type Diagnosis = { level: 'info' | 'warn'; text: string }

export type RunTiming = {
  started_at: string | null
  finished_at: string | null
  wall_s: number | null
  model_time_s: number | null
  overhead_s: number | null
  rows: number
  rows_per_s: number | null
  concurrency: number | null
  parallelism: number | null
  load_s: number | null
  latency_ms: { mean: number | null; p50: number | null; p95: number | null; p99: number | null; max: number | null }
  tokens: {
    prompt_total: number | null
    completion_total: number | null
    prompt_mean: number | null
    completion_mean: number | null
    tokens_per_second_wall: number | null
  }
  ms_per_completion_token: number | null
  ms_per_100_prompt_tokens: number | null
  series: Array<[number, number]>
  by_prompt_tokens: LatencyBucket[]
  by_completion_tokens: LatencyBucket[]
  slowest: SlowRow[]
  diagnosis: Diagnosis[]
}

export type RunEnergy = {
  energy_j: number | null
  mean_power_w: number | null
  peak_mem_gb: number | null
  j_per_1k_tokens: number | null
  power_timeline: Array<[number, number, number | null]> | null
}

export type QualityGate = {
  name: string
  ok: boolean
  actual: number | null
  threshold: number | null
  comparator: string
  description: string
}

export type RunQuality = {
  summary: string
  primary: { name: string; value: number | null; ci: [number, number] | null }
  gates: QualityGate[]
  lift: { over_floor: number | null; gap_to_ceiling: number | null }
  confusions: Array<{ gold: string; pred: string; n: number }>
  by_class: Array<{ label: string; support: number; precision: number; recall: number; f1: number }>
  miss_reasons: Array<{ name: string; n: number }>
  worst_cases: Array<{ id: string; prompt: string; reference: string; prediction: string; reason: string }>
}

export type RunDetails = {
  run_id: string
  settings: RunSettings
  timing: RunTiming
  energy: RunEnergy
  quality: RunQuality
}

/** A case as stored for a run; newer runs also keep the model's raw output. */
export type RunCase = CaseRow & { raw_prediction?: string | null }

/** Run meta as listed: newer runs carry a one-line settings summary. */
export type RunMetaWithSettings = RunMeta & { settings_label?: string | null }

export const getRunDetails = (id: string) => api<RunDetails>(`/api/runs/${id}/details`)
