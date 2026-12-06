import { api, json } from './core'
import type { Job } from './jobs'

export type VisionExperiment = {
  id: string
  name: string
  status: string
  created_at: string
  finished_at?: string
  progress: { phase: string; done: number; total: number }
  dataset_ids: string[]
  runs: Array<{ model_id: string; task: string; dataset_id: string; status: string; run_id?: string | null; error?: string | null }>
  /** Per split, image count by outcome: succeeded, parse_failed, failed. Set once the vision stage ends. */
  row_status?: Record<string, Record<string, number>> | null
  warnings: string[]
  error?: string
}

export type VisionExperimentInput = {
  name: string
  source: Record<string, unknown>
  vision_model_id: string
  vision_prompt: string
  downstream_prompt: string
  state_schema?: Record<string, unknown>
  tasks: string[]
  models: string[]
  eval_split: 'test' | 'gold'
  limit?: number
  seed: number
  library_id?: string
  judge_model?: string
}

export const getVisionExperiments = () => api<VisionExperiment[]>('/api/vision/experiments')
export const createVisionExperiment = (input: VisionExperimentInput) =>
  api<Job>('/api/vision/experiments', json('POST', input))
export const getVisionSmokeJob = (input: { model_id: string; image_path: string }) =>
  api<Job>('/api/vision/smoke', json('POST', input))
/** `stale`: it passed, but the model revision or vLLM image changed since. */
export const getVisionSmokeStatus = (modelId: string) =>
  api<{ status: 'not_run' | 'passed' | 'failed' | 'stale'; error?: string; tested_at?: string }>(`/api/vision/smoke/${encodeURIComponent(modelId)}`)
export const cancelVisionExperiment = (id: string) =>
  api<Job>(`/api/vision/experiments/${encodeURIComponent(id)}/cancel`, { method: 'POST' })
