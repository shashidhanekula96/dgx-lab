import { api, errorDetail, type Check, type DataChecks } from './core'
import type { Job } from './jobs'

export const DATASET_TASKS = ['categorize', 'route', 'extract', 'summarize', 'probability', 'instruct', 'toolcall'] as const
export type DatasetTask = (typeof DATASET_TASKS)[number]

export type SourceSplit = { config: string; split: string }
export type InspectResult = {
  columns: string[]
  rows: Array<Record<string, unknown>>
  splits: SourceSplit[]
}

export type FieldMap = {
  text: string | null
  label: string | null
  context: string | null
  question: string | null
  answer: string | null
}

export type DatasetBuildSpec = {
  source: string
  config?: string
  hf_splits?: string[]
  sample?: number | null
  seed: number
  ratios: { train: number; test: number; gold: number }
  fields: FieldMap
  label_names?: string[]
  prompt: string
}

export type NewDatasetCard = {
  id: string
  name: string
  task: DatasetTask
  license: string
  source: string
  local_dir: string
  description?: string
  build: DatasetBuildSpec
}

export type DatasetCheck = Check & { severity?: 'warn' }

export type DatasetReport = Omit<DataChecks, 'checks'> & {
  checks: DatasetCheck[]
  card: {
    source: string | null
    license: string | null
    task: string | null
    sha256: Record<string, string | null>
    build: DatasetBuildSpec | null
    built_at: string | null
  }
}

async function send<T>(path: string, method: string, body?: unknown): Promise<T> {
  try {
    return await api<T>(path, {
      method,
      headers: { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch (err) {
    throw errorDetail(err)
  }
}

export const inspectDatasetSource = (source: string, config?: string) =>
  send<InspectResult>('/api/datasets/inspect', 'POST', { source, config: config || null })
export const createDataset = (card: NewDatasetCard) => send<NewDatasetCard>('/api/datasets', 'POST', card)
export const buildDataset = (id: string) => send<Job>(`/api/datasets/${encodeURIComponent(id)}/build`, 'POST')
export const getDatasetReport = (id: string) => api<DatasetReport>(`/api/datasets/${encodeURIComponent(id)}/checks`)
