const API_BASE = import.meta.env.VITE_API_BASE ?? ''

/** Absolute URL for links and downloads that bypass fetch (exports, file downloads). */
export const apiUrl = (path: string) => `${API_BASE}${path}`

/** RequestInit for a JSON body. */
export const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: body === undefined ? undefined : JSON.stringify(body),
})

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: 'application/json', ...(init?.headers ?? {}) },
    ...init,
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(text || `${res.status} ${res.statusText}`)
  }
  return res.json() as Promise<T>
}

export type Check = { name: string; ok: boolean; detail: string }

export type Monitor = {
  ts: string
  data_root: string
  host: { ok: boolean; summary: string; checks: Check[] }
  disk: { path: string; total_gb: number; used_gb: number; free_gb: number }
  gpu: {
    ok: boolean
    gpus?: Array<{
      name?: string
      temp_c?: number | null
      util_pct?: number | null
      mem_used_mib?: number | null
      mem_total_mib?: number | null
      power_w?: number | null
    }>
    error?: string
  }
  runtime: {
    locked: boolean
    model_present: boolean
    model_dir: string | null
    lock?: Record<string, unknown> | null
    smoke?: Record<string, unknown> | null
    admit?: Record<string, unknown> | null
  }
  runs: { count: number; by_status: Record<string, number>; recent: RunMeta[] }
}

export type ModelEngine = 'laya' | 'jev' | 'vllm' | 'ollama' | 'openai' | 'vllm-decision' | 'planned'

/** Chat models: run settings, prompt templates, benchmarks. vLLM loads on this GPU; Ollama and endpoints need no swap. */
export const CHAT_ENGINES: ReadonlySet<string> = new Set(['vllm', 'ollama', 'openai'])

/** Where an Ollama / OpenAI-compatible model is reached. The API key itself never leaves the server. */
export type EndpointInfo = {
  base_url: string
  model: string
  api_key_env: string
  /** null when the card names no key variable. */
  key_set: boolean | null
  remote: boolean
  allow_remote: boolean
  insecure_http: boolean
  server: 'vllm' | 'openai' | 'other'
  /** Ollama only: the local Ollama server answered. */
  server_up?: boolean
}

export type ModelCard = {
  id: string
  name: string
  repo: string
  modality: string
  role: string
  phase: number
  license: string
  tasks: string[]
  params_b: number
  dtype: string
  alignment: string
  engine: ModelEngine
  reasoning: boolean
  attachable: boolean
  /** `native`: vLLM parses tool calls (serve.tool_parser). `prompt`: tools are described in the prompt. */
  tool_calling?: 'native' | 'prompt'
  local_dir: string
  installed: boolean
  size_gb: number
  status: string
  notes: string
  endpoint?: EndpointInfo | null
  /** True for models the lab's own vLLM server loads one at a time. */
  needs_swap?: boolean
}

export type DatasetCard = {
  id: string
  name: string
  task: string
  phase: number
  license: string
  description: string
  source?: string
  local_dir: string
  rows: number
  ready: boolean
  splits?: { train: number; test: number; gold: number }
}

export type LibraryPack = {
  id: string
  name: string
  tasks: string[]
  primary: string
  scorer_id: string
  description: string
  metrics: string[]
  gates: string[]
  definitions?: Record<string, string>
  /** Set when a judge model scores this library: score, rag or criteria. */
  judge_mode?: 'score' | 'rag' | 'criteria'
  slice_by?: string
}

export type DataChecks = {
  dataset_id: string
  ok: boolean
  summary: string
  checks: Check[]
  labels: Record<string, Record<string, number>>
  counts: Record<string, number>
  hashes: Record<string, string | null>
}

export type BoardState = {
  kind: 'grid' | 'snake'
  width: number
  height: number
  walls?: Array<[number, number]>
  goal?: [number, number]
  position?: [number, number]
  start?: [number, number]
  snake?: Array<[number, number]>
  food?: [number, number]
  direction?: string
  alive?: boolean
  score?: number
  level?: number
}

export type TranscriptStep = {
  step: number
  action: string | null
  valid: boolean
  format_ok: boolean
  reward: number
  decision_latency_ms?: number
  level?: number
  score?: number
  observation?: string
  board?: string
  length?: number
  events?: string[]
  raw?: string
  thought?: string
  error?: string | null
  state: BoardState
}

export type PreviewRow = { id: string; prompt: string; reference: string; world?: BoardState; fields?: Record<string, string> }

export type Gate = {
  name: string
  ok: boolean
  actual: number | null
  threshold: number | null
  comparator?: string
  detail: string
  description?: string
  how?: string
  label?: string
  n?: number | null
  caveat?: string | null
  applied?: boolean
}

export type CaseRow = {
  id: string
  prompt: string
  reference: string
  prediction: string
  ok: boolean
  exact?: boolean
  f1: number
  format_ok?: boolean
  latency_ms: number
  completion_tokens?: number
  prompt_tokens?: number
  fail_reason?: string | null
  gold_label?: string
  pred_label?: string
  rouge1?: number
  brier?: number
  abs_error?: number
  episode_return?: number
  invalid_actions?: number
  steps?: number
  transcript?: TranscriptStep[]
  crashed?: boolean
  instruction_accuracy?: number
  name_accuracy?: number
  // Tool calls
  arg_accuracy?: number
  calls_expected?: number
  calls_made?: number
  calls?: Array<{ name: string; arguments: Record<string, unknown> }>
  reply_readable?: boolean
  missing_required?: number
  abstain_expected?: boolean
  tool_mode?: 'native' | 'prompt'
  /** The case's value of the library's slice field (tool category, domain). */
  slice?: string
  // Judge
  judge_score?: number
  judge_reason?: string
  judge_ok?: boolean
  judge_format_ok?: boolean
  // RAG
  faithfulness?: number
  answer_relevancy?: number
  context_precision?: number
  context_recall?: number
  answer_correctness?: number
  claims?: Array<{ text: string; supported: boolean; context: number | null }>
  contexts_useful?: boolean[]
  // Generation
  rubric_score?: number
  criteria_scores?: Record<string, number>
  criteria_reasons?: Record<string, string>
  pairwise?: number
  pairwise_verdicts?: Array<{ order: string; winner: string; reason: string }>
  checks_passed?: number
  checks_total?: number
}

export type RunProfile = {
  started_at?: string
  finished_at?: string
  runner?: string
  n?: number
  mean_latency_ms?: number
  p50_latency_ms?: number
  p95_latency_ms?: number
  p99_latency_ms?: number
  max_latency_ms?: number
  tokens_per_second?: number
  gpu_start?: Monitor['gpu']
  gpu_end?: Monitor['gpu']
}

export type StatSummary = {
  n: number
  min: number | null
  max: number | null
  mean: number | null
  p50: number | null
  p95: number | null
  p99: number | null
}

export type HistBin = { lo: number; hi: number; n: number }

export type FailStackItem = { name: string; n: number }

export type CatalogGate = Gate & { applied?: boolean }

export type RunInsights = {
  n: number
  passed: number
  failed: number
  task: string
  fail_stack: FailStackItem[]
  fail_reasons: Array<{ id: string; reason: string | null }>
  telemetry: StatSummary & {
    histogram: HistBin[]
    total_latency_ms: number
    cases_per_second: number | null
    token_basis?: string
    tokens_per_second: number | null
    tokens_per_second_p50: number | null
    tokens_per_second_p95: number | null
    completion_tokens: StatSummary | null
    prompt_tokens: StatSummary | null
  }
  input: {
    prompt_chars: StatSummary
    prompt_whitespace_tokens: StatSummary
    gold_chars: StatSummary
    empty_gold: number
    prompt_length_buckets: Array<{ name: string; n: number; mean_chars: number }>
    prompt_histogram: HistBin[]
    gold_histogram: HistBin[]
    gold_labels: Array<{ label: string; n: number }>
  }
  output: {
    pred_chars: StatSummary
    pred_whitespace_tokens: StatSummary
    pred_histogram: HistBin[]
    exact: number
    format_ok: number
    format_ok_rate: number
    mean_f1: number
    approx_tokens_chars_over_4: { note: string; mean: number | null }
  }
  kpi: {
    scalars: Array<{ name: string; value: number; label: string; how: string }>
    gates: CatalogGate[]
    caveat: string | null
  }
}

export type ScoringExplain = {
  task?: string
  rule?: string
  primary?: string
  library_id?: string
  definitions?: Record<string, string>
  n?: number | null
  caveat?: string | null
  labels?: Record<string, string>
}

export type RunReport = {
  run_id: string
  meta: RunMeta
  library: LibraryPack | null
  scoring?: ScoringExplain
  profile?: RunProfile | null
  insights?: RunInsights
  metrics: {
    primary?: string
    primary_value?: number
    n?: number
    dataset_id?: string
    dataset_sha256?: string
    split?: string
    runner?: string
    library_id?: string
    interval?: { metric: string; low: number; high: number; seed: number }
    slices?: Array<{ name: string; n: number; primary: string; value: number }>
    /** Primary score per value of the library's slice field: tool category, knowledge domain. */
    by_slice?: Array<{ name: string; n: number; primary: string; value: number }>
    /** Mean judge score per writing criterion, 0..1. */
    criteria?: Record<string, number>
    /** Answers are saved; the judge pass has not run yet. */
    pending_judge?: boolean
    per_class?: Array<{ label: string; precision: number; recall: number; f1: number; support: number }>
    confusion?: Array<{ gold: string; predicted: string; n: number }>
    kpi?: { ok: boolean; gates: Gate[] }
    success_rate?: number
    exact_match?: number
    mean_f1?: number
    format_validity_rate?: number
    row_limit?: number | null
    mean_latency_ms?: number
    p95_latency_ms?: number
    max_latency_ms?: number
    tokens_per_second?: number
    accuracy?: number
    macro_f1?: number
    rouge1?: number
  } | null
  baseline: { run_id: string; primary_value: number; lift: number; note: string } | null
  oracle: { run_id: string; primary_value: number; gap: number; note: string } | null
}

export type Disagreement = {
  id: string
  prompt: string
  reference: string
  left_prediction: string
  right_prediction: string
}

export type Leaderboard = {
  dataset_id: string
  split: string
  boards: Array<{
    dataset_sha256: string
    library_id: string
    row_limit: number | null
    primary: string | null
    runs: Array<{
      run_id: string
      model_id?: string
      runner?: string
      status?: string
      primary?: string
      primary_value: number
    }>
  }>
}

export type RunMeta = {
  run_id: string
  status: string
  created_at?: string
  source_config?: string
  note?: string
  model_id?: string
  dataset_id?: string
  runner?: string
  split?: string
  task?: string
  library_id?: string
  dataset_sha256?: string
  row_limit?: number | null
  primary?: string
  primary_value?: number
  n?: number
  mean_latency_ms?: number
}

export type PipelineProgress = {
  active: boolean
  phase: 'idle' | 'starting' | 'scoring' | 'judging'
  done: number
  total: number
  message: string
  elapsed_s: number | null
  cases_per_s: number | null
  eta_s: number | null
  model_id?: string
  dataset_id?: string
  split?: string
  runner?: string
  row_limit?: number | null
  started_at?: string
  updated_at?: string
  pid?: number
  stop_requested?: boolean
  mode?: string
  task?: string
  library_id?: string
  settings_label?: string
  concurrency?: number
  has_system_prompt?: boolean
  live?: LiveStats
}

export type LiveRow = { id: string | number | null; prompt: string; reference: string; prediction: string; ok: boolean | null; latency_ms: number }

/** Running totals for a score in progress. Absent for runs that do not report them. */
export type LiveStats = {
  rows: number
  accuracy: number | null
  concurrency: number
  latency_ms: { mean: number; p50: number; p95: number; max: number; last: number } | null
  completion_tokens: number
  prompt_tokens: number
  avg_output_tokens: number | null
  tokens_per_s: number | null
  power_w: number | null
  memory_gb: number | null
  power_trail: number[]
  recent: LiveRow[]
}

export type ModelReadiness = {
  model_id: string
  attachable: boolean
  engine: string
  installed: boolean
  served_name: string
  expected_runner: string | null
  serving: boolean
  blocker: string | null
}

export type PipelineSpec = {
  stages: string[]
  runners: string[]
  splits: string[]
  models: ModelCard[]
  datasets: DatasetCard[]
  libraries: LibraryPack[]
}

export type PipelineResult = {
  run_id: string
  status: string
  metrics: Record<string, number | string>
  kpi: { ok: boolean; gates: Array<{ name: string; ok: boolean; actual: number | null; threshold: number | null; detail: string }> }
}

export type GenerationSettings = {
  temperature?: number
  max_tokens?: number
  top_p?: number
  frequency_penalty?: number
  presence_penalty?: number
  /** Reasoning models only: false sends enable_thinking=false and defaults max_tokens to 128. */
  thinking?: boolean
}

export const getMonitor = () => api<Monitor>('/api/monitor')
export const getRuns = () => api<{ runs: RunMeta[]; data_root: string }>('/api/runs')
export const getRun = (id: string) => api<Record<string, unknown>>(`/api/runs/${id}`)
export const getDatasets = () => api<{ datasets: DatasetCard[] }>('/api/datasets')
export const getLibraries = () => api<{ libraries: LibraryPack[] }>('/api/libraries')
export const getDatasetPreview = (id: string, split = 'gold', limit = 5) =>
  api<{ rows: PreviewRow[] }>(`/api/datasets/${id}/preview?split=${split}&limit=${limit}`)
export const datasetDownloadUrl = (id: string, split: string) => apiUrl(`/api/datasets/${id}/download?split=${split}`)
export const getPipeline = () => api<PipelineSpec>('/api/pipeline')
export const getPipelineProgress = () => api<PipelineProgress>('/api/pipeline/progress')
export const stopPipeline = () => api<PipelineProgress>('/api/pipeline/stop', { method: 'POST' })
export const getReadiness = () => api<{ token_set: boolean; models: ModelReadiness[] }>('/api/pipeline/readiness')
export function errorDetail(err: unknown) {
  const text = err instanceof Error ? err.message : String(err)
  try {
    const parsed = JSON.parse(text) as { detail?: unknown }
    // FastAPI's bare "Not Found" / "Method Not Allowed" mean the server has no such route: it predates this page.
    if (parsed.detail === 'Method Not Allowed' || parsed.detail === 'Not Found') {
      return new Error('The lab server does not have this feature. It is probably an older version still running: restart it with ./scripts/lab-server and reload the page.')
    }
    if (typeof parsed.detail === 'string') return new Error(parsed.detail)
  } catch (inner) {
    if (inner instanceof SyntaxError) return err instanceof Error ? err : new Error(text)
    if (inner instanceof Error) return inner
  }
  return err instanceof Error ? err : new Error(text)
}

export const getReport = (id: string) => api<RunReport>(`/api/runs/${id}/report`)
export const getCases = (id: string, failed = false) =>
  api<{ cases: CaseRow[] }>(`/api/runs/${id}/cases${failed ? '?failed=true' : ''}`)
export const runExportUrl = (id: string, kind: 'metrics' | 'cases') => apiUrl(`/api/runs/${id}/export?kind=${kind}`)
export const runMlflowUrl = (id: string) => apiUrl(`/api/runs/${id}/export/mlflow`)

export type DeleteResult = { deleted: boolean; preview?: boolean; paths: string[] }

function flagQuery(flags: Record<string, boolean | undefined>) {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(flags)) {
    if (value === undefined) continue
    params.set(key, value ? 'true' : 'false')
  }
  const text = params.toString()
  return text ? `?${text}` : ''
}

export const previewDeleteRun = (id: string) =>
  api<DeleteResult>(`/api/runs/${id}${flagQuery({ preview: true })}`, { method: 'DELETE' })
export const deleteRun = (id: string) => api<DeleteResult>(`/api/runs/${id}`, { method: 'DELETE' })
export const previewDeleteModel = (id: string, flags: { remove_catalog?: boolean; remove_weights?: boolean }) =>
  api<DeleteResult>(`/api/models/${id}${flagQuery({ preview: true, ...flags })}`, { method: 'DELETE' })
export const deleteModel = (id: string, flags: { remove_catalog?: boolean; remove_weights?: boolean }) =>
  api<DeleteResult>(`/api/models/${id}${flagQuery(flags)}`, { method: 'DELETE' })
export const previewDeleteDataset = (id: string, flags: { remove_catalog?: boolean; remove_local?: boolean }) =>
  api<DeleteResult>(`/api/datasets/${id}${flagQuery({ preview: true, ...flags })}`, { method: 'DELETE' })
export const deleteDataset = (id: string, flags: { remove_catalog?: boolean; remove_local?: boolean }) =>
  api<DeleteResult>(`/api/datasets/${id}${flagQuery(flags)}`, { method: 'DELETE' })
export const compareRuns = (left: string, right: string) =>
  api<{
    left: string
    right: string
    comparable: boolean
    compare_reason: string
    paired: {
      shared: number
      win: number
      loss: number
      tie: number
      left_only: Disagreement[]
      right_only: Disagreement[]
    } | null
    metrics_diff: Record<string, { left: number | string | null; right: number | string | null }>
    left_metrics: Record<string, number | string> | null
    right_metrics: Record<string, number | string> | null
    left_status: string
    right_status: string
  }>(`/api/runs/${left}/compare/${right}`)
