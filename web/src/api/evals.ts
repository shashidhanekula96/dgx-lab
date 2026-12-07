import { api, errorDetail, json } from './core'
import type { Job } from './jobs'

export type EvalKindId = 'classify' | 'extract' | 'instruct' | 'probability' | 'tools' | 'rag' | 'generation' | 'expertise'

export type EvalKind = {
  id: EvalKindId
  label: string
  summary: string
  tasks: string[]
  sample_dataset: string
  /** Metrics shown in the suite matrix, in order. */
  headline: string[]
  library_id: string
  needs_judge: boolean
  metric_definitions: Record<string, string>
}

export type SliceScore = { name: string; n: number; primary: string; value: number }

export type SuiteCellStatus = 'queued' | 'running' | 'awaiting_judge' | 'judging' | 'passed' | 'failed_kpi' | 'failed' | 'cancelled'

export type SuiteCell = {
  model_id: string
  dataset_id: string
  task: string
  status: SuiteCellStatus
  run_id?: string | null
  primary?: string | null
  primary_value?: number | null
  metrics?: Record<string, number>
  by_slice?: SliceScore[]
  criteria?: Record<string, number>
  kpi_ok?: boolean | null
  error?: string | null
}

export type SuiteConfig = {
  name: string
  kind: EvalKindId
  dataset_ids: string[]
  models: string[]
  judge_model: string | null
  eval_split: 'test' | 'gold'
  limit: number | null
  library_id: string | null
}

export type SuiteEstimate = { cells: number; model_swaps: number; candidate_calls: number; judge_rows: number }

export type SuitePhase = 'generating' | 'judging' | 'complete'

export type EvalSuite = {
  id: string
  name: string
  kind: EvalKindId
  status: 'running' | 'succeeded' | 'failed' | 'cancelled' | 'interrupted'
  created_at: string
  finished_at?: string
  config: SuiteConfig
  warnings: string[]
  estimate: SuiteEstimate
  progress: { phase: SuitePhase; done: number; total: number; model_id?: string; dataset_id?: string; serving?: string }
  runs: SuiteCell[]
  error?: string
}

export type EvalSuiteSummary = Pick<EvalSuite, 'id' | 'name' | 'kind' | 'status' | 'created_at' | 'finished_at' | 'progress' | 'error' | 'warnings'> & {
  models: string[]
  judge_model: string | null
  runs: Array<Pick<SuiteCell, 'model_id' | 'dataset_id' | 'task' | 'status' | 'run_id' | 'primary' | 'primary_value' | 'error'>>
}

export type SuiteInput = {
  name?: string
  kind: EvalKindId
  dataset_ids: string[]
  models: string[]
  judge_model?: string | null
  eval_split: 'test' | 'gold'
  limit?: number | null
  library_id?: string | null
}

export type SuitePlan = { config: SuiteConfig; warnings: string[]; needs_judge: boolean; estimate: SuiteEstimate }

const base = '/api/evals'

async function send<T>(path: string, method: string, body?: unknown): Promise<T> {
  try {
    return await api<T>(path, json(method, body))
  } catch (err) {
    throw errorDetail(err)
  }
}

export const getEvalKinds = () => api<EvalKind[]>(`${base}/kinds`)
export const getEvalSuites = () => api<EvalSuiteSummary[]>(`${base}/suites`)
export const getEvalSuite = (id: string) => api<EvalSuite>(`${base}/suites/${encodeURIComponent(id)}`)
/** Validation, warnings and a work estimate; starts nothing. */
export const planEvalSuite = (input: SuiteInput) => send<SuitePlan>(`${base}/suites/plan`, 'POST', input)
export const startEvalSuite = (input: SuiteInput) => send<Job>(`${base}/suites`, 'POST', input)
export const cancelEvalSuite = (id: string) => send<Job>(`${base}/suites/${encodeURIComponent(id)}/cancel`, 'POST')
/** Serve the judge and (re)score a saved run's answers. Predictions are not regenerated. */
export const rejudgeRun = (runId: string, judgeModel: string) =>
  send<Job>(`/api/runs/${encodeURIComponent(runId)}/rejudge`, 'POST', { judge_model: judgeModel })
