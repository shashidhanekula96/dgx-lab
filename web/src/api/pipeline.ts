// pipeline API: async scoring jobs, sweeps and prompt templates.
import { api, json, type GenerationSettings, type LibraryPack } from './core'
import type { Job } from './jobs'

/** Generation overrides for a run or the model defaults. Blank (undefined) means inherit. */
export type GenerationParams = GenerationSettings & {
  /** Requests in flight while scoring, 1 to 64. Not sent to the model. */
  concurrency?: number
}

export type PipelineRunBody = {
  model_id: string
  dataset_id: string
  split: string
  /** Omit for the model's own runner; 'oracle' or 'baseline' for the reference modes. */
  runner?: string
  /** Omit for the task's default scorer. */
  library_id?: string
  limit: number | null
  generation?: GenerationParams
  system_prompt?: string
  decision_adapter?: 'auto' | 'none' | 'reference-choice'
  prompt_id?: string
  judge_model?: string
}

/** Starts a pipeline-run job. Its result is a PipelineResult once it succeeds. */
export const runPipeline = (body: PipelineRunBody) => api<Job>('/api/pipeline/run', json('POST', body))

export type SweepBody = {
  models?: string[]
  datasets?: string[]
  cells?: Array<{ model_id: string; dataset_id: string }>
  split: string
  limit: number | null
  prompt_id?: string
  library_id?: string
  judge_model?: string
  generation?: GenerationParams
  skip_existing: boolean
}

export type SweepCellStatus = 'done' | 'skipped' | 'failed' | 'unsupported'

export type SweepResult = {
  cells: Array<{ model_id: string; dataset_id: string; status: SweepCellStatus; run_id?: string; error?: string }>
  swaps: Array<{ model_id: string; load_s: number | null }>
}

export const startSweep = (body: SweepBody) => api<Job>('/api/sweeps', json('POST', body))

export type PromptTemplate = { id: string; task: string; system: string; user: string; prompt_sha: string }

export const getPrompts = (task?: string) =>
  api<{ prompts: PromptTemplate[] }>(`/api/prompts${task ? `?task=${encodeURIComponent(task)}` : ''}`)

/** A scorer as /api/pipeline lists it. default false means it is never picked automatically. */
export type Scorer = LibraryPack & { default?: boolean }
