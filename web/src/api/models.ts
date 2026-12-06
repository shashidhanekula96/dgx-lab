import { api, json, type ModelCard, type ModelReadiness } from './core'
import type { Job } from './jobs'
import type { GenerationParams } from './pipeline'

/** The settings block of a model card. Blank fields inherit the server defaults. */
export type ModelDefaults = {
  system_prompt: string
  prompt_id: string | null
  generation: GenerationParams
}

export type ModelSettingsBody = {
  system_prompt?: string
  prompt_id?: string | null
  generation?: GenerationParams
}

export type ServeSettings = {
  max_model_len?: number
  gpu_memory_utilization?: number
  extra_args?: string[]
}

/** /api/models row with the fields the Models page edits and shows. */
export type ModelCardDetail = ModelCard & {
  family?: string | null
  served_name: string
  weight_files: number
  config_path: string
  serve: ServeSettings
  revision: string | null
  revision_pin: string | null
  downloaded_at: string | null
  defaults?: ModelDefaults
}

export type EndpointInput = {
  base_url?: string
  model?: string
  api_key_env?: string
  allow_remote?: boolean
  insecure_http?: boolean
  server?: 'vllm' | 'openai' | 'other'
}

export type ProbeResult = {
  ok: boolean
  base_url: string
  model: string
  remote?: boolean
  models: string[]
  reply?: string
  latency_ms?: number
  error?: string
}

export type ModelCardInput = {
  id: string
  name: string
  repo?: string
  served_name?: string
  local_dir?: string
  family?: string
  dtype?: string
  params_b?: number
  reasoning?: boolean
  tasks?: string[]
  license?: string
  alignment?: string
  engine?: string
  notes?: string
  revision?: string
  serve?: ServeSettings
  endpoint?: EndpointInput
}

export type ServingRecord = {
  model_id: string | null
  served_name?: string
  image?: string
  image_digest?: string
  model_revision?: string | null
  started_at?: string
  ready_at?: string | null
  load_s?: number | null
  smoke_ok?: boolean | null
  stopped_at?: string
}

export type ServeStatus = {
  model_id: string | null
  status: 'idle' | 'starting' | 'waiting' | 'ready' | 'failed' | 'stopping'
  serving: boolean
  blocker?: string | null
  model_readiness?: ModelReadiness | null
  log?: string
  load_s: number | null
  job: Job | null
  serving_record: ServingRecord
}

export type RunRepro = {
  run_id: string
  kind: 'pipeline' | 'experiment'
  cli: string
  curl: string
  args: Record<string, unknown>
  shas: Record<string, string | null>
}

export const getModelCards = () => api<{ models: ModelCardDetail[] }>('/api/models')
export const createModelCard = (card: ModelCardInput) => api<ModelCardDetail>('/api/models', json('POST', card))
export const updateModelCard = (id: string, card: ModelCardInput) =>
  api<ModelCardDetail>(`/api/models/${encodeURIComponent(id)}`, json('PUT', card))
export const downloadModelWeights = (id: string) =>
  api<Job>(`/api/models/${encodeURIComponent(id)}/download`, { method: 'POST' })
export const probeModel = (id: string) => api<ProbeResult>(`/api/models/${encodeURIComponent(id)}/probe`, { method: 'POST' })
export const serveModel = (id: string) => api<Job>(`/api/models/${encodeURIComponent(id)}/serve`, { method: 'POST' })
export const stopServing = () => api<Job>('/api/serve/stop', { method: 'POST' })
export const getServeStatus = () => api<ServeStatus>('/api/serve')
export const getRunRepro = (runId: string) => api<RunRepro>(`/api/runs/${encodeURIComponent(runId)}/repro`)
export const updateModelSettings = (id: string, body: ModelSettingsBody) =>
  api<ModelCardDetail>(`/api/models/${encodeURIComponent(id)}/settings`, json('PUT', body))

const num = (value: number) => String(Number(value.toFixed(3)))

/** One line such as "thinking off · temp 0 · 128 tokens · concurrency 8". Mirrors the backend label; empty when nothing is set. */
export function settingsLabel(
  gen: GenerationParams,
  opts: { reasoning?: boolean; systemPrompt?: string; promptId?: string | null } = {},
): string {
  const set = Object.values(gen).some((value) => value !== undefined && value !== null)
  const parts: string[] = []
  if (set) {
    if (gen.thinking !== undefined) parts.push(gen.thinking ? 'thinking on' : 'thinking off')
    else if (opts.reasoning) parts.push('thinking on')
    if (gen.temperature !== undefined) parts.push(`temp ${num(gen.temperature)}`)
    if (gen.top_p !== undefined) parts.push(`top_p ${num(gen.top_p)}`)
    if (gen.frequency_penalty !== undefined) parts.push(`freq ${num(gen.frequency_penalty)}`)
    if (gen.presence_penalty !== undefined) parts.push(`pres ${num(gen.presence_penalty)}`)
    if (gen.max_tokens !== undefined) parts.push(`${Math.round(gen.max_tokens)} tokens`)
    parts.push(`concurrency ${Math.round(gen.concurrency ?? 1)}`)
  }
  if (opts.promptId) parts.push(`prompt ${opts.promptId}`)
  else if (opts.systemPrompt?.trim()) parts.push('base prompt')
  return parts.join(' · ')
}

export function definedOnly(gen: GenerationParams): GenerationParams {
  return Object.fromEntries(Object.entries(gen).filter(([, value]) => value !== undefined && value !== null)) as GenerationParams
}

/** Overrides win over the model's defaults field by field; undefined fields inherit. */
export function mergeGeneration(base: GenerationParams | undefined, over: GenerationParams): GenerationParams {
  return { ...definedOnly(base ?? {}), ...definedOnly(over) }
}
