import { api, json } from './core'
import type { GenerationParams, PromptTemplate } from './pipeline'

/** Tasks a prompt template can target (the backend's accepted names). */
export const PROMPT_TASKS = ['categorize', 'route', 'extract', 'summarize', 'probability', 'instruct', 'toolcall', 'decide', 'smoke'] as const

export type PromptInput = { id: string; task: string; system: string; user: string }
export type ChatMessage = { role: string; content: string }
export type PromptPreview = {
  prompt: PromptTemplate
  rows: Array<{ id: string; reference: string | null; messages: ChatMessage[] }>
}

export const createPrompt = (body: PromptInput) => api<PromptTemplate>('/api/prompts', json('POST', body))
export const updatePrompt = (id: string, body: PromptInput) =>
  api<PromptTemplate>(`/api/prompts/${encodeURIComponent(id)}`, json('PUT', body))
export const deletePrompt = (id: string) =>
  api<{ deleted: boolean; id: string }>(`/api/prompts/${encodeURIComponent(id)}`, { method: 'DELETE' })
export const previewPrompt = (id: string, dataset_id: string, split = 'gold') =>
  api<PromptPreview>(`/api/prompts/${encodeURIComponent(id)}/preview`, json('POST', { dataset_id, split }))

export type PlaygroundBody = {
  model_id: string
  dataset_id?: string
  split?: string
  index?: number
  user?: string
  system_prompt?: string
  prompt_id?: string
  generation?: GenerationParams
}

export type PlaygroundResult = {
  messages: ChatMessage[]
  params: Record<string, unknown>
  raw: string
  prediction: string
  reference: string | null
  scored: { ok: boolean; [metric: string]: unknown } | null
  latency_ms: number
  prompt_tokens: number
  completion_tokens: number
  tokens_per_second: number | null
  effective: { system_prompt: string; prompt_id: string | null; generation: GenerationParams }
}

export const runPlayground = (body: PlaygroundBody) => api<PlaygroundResult>('/api/playground', json('POST', body))

const FILL = /\{([A-Za-z_][A-Za-z0-9_]*)\}/g

/** Client-side mirror of prompts.render: {name} from the row's fields, {input} the stored prompt; unknown names stay. */
export function renderTemplate(
  card: { system: string; user: string },
  row: { prompt: string; fields?: Record<string, unknown> },
): ChatMessage[] {
  const values: Record<string, string> = {}
  for (const [key, value] of Object.entries(row.fields ?? {})) if (value != null) values[key] = String(value)
  if (!('input' in values)) values.input = row.prompt
  const fill = (text: string) => text.replace(FILL, (whole, name: string) => values[name] ?? whole)
  const system = fill(card.system)
  return [...(system.trim() ? [{ role: 'system', content: system }] : []), { role: 'user', content: fill(card.user) }]
}
