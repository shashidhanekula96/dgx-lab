import { api, json, apiUrl, compareRuns, type Leaderboard } from './core'

export type MatrixVariant = {
  run_id: string
  prompt_id?: string | null
  prompt_sha?: string | null
  settings_label?: string | null
  primary_value: number
  created_at?: string | null
}

export type MatrixCell = {
  run_id: string
  runner?: string | null
  status?: string | null
  primary?: string | null
  primary_value: number
  kpi_ok?: boolean | null
  p50_latency_ms?: number | null
  p95_latency_ms?: number | null
  tokens_per_second?: number | null
  j_per_1k_tokens?: number | null
  peak_mem_gb?: number | null
  load_s?: number | null
  created_at?: string | null
  settings_label?: string | null
  variants: MatrixVariant[]
  [metric: string]: unknown
}

export type MatrixModel = {
  id: string
  name: string
  params_b?: number | null
  size_gb?: number | null
  /** Oracle (ceiling) and baseline (floor) rows: no model is loaded, they bound the real scores. */
  reference?: boolean
}
export type MatrixDataset = { id: string; name: string; task?: string | null; empty: boolean }

export type KpiMatrix = {
  split: string
  row_limit: number | 'all' | null
  models: MatrixModel[]
  datasets: MatrixDataset[]
  cells: Record<string, Record<string, MatrixCell>>
}

export type Constraint = {
  dataset?: string
  task?: string
  model?: string
  metric?: string
  op: '>=' | '<=' | '>' | '<'
  value: number
}

export type RequirementsProfile = {
  id: string
  name: string
  split: string
  /** any: newest run at any row count, like the matrix's default filter. */
  row_limit: 'any' | 'all' | number
  constraints: Constraint[]
  weights: Record<string, number>
}

export type RequirementCheck = {
  constraint: string
  dataset: string | null
  actual: number | null
  threshold: number
  op: string
  ok: boolean
}

export type MissingRun = { model_id: string; dataset_id: string; split: string; limit: number | null }

export type SignificanceEntry = {
  dataset_id: string
  a: string
  b: string
  metric: string
  n_paired: number
  delta: number | null
  ci_low: number | null
  ci_high: number | null
  p_value: number | null
  tie: boolean
}

export type RankedModel = {
  rank: number
  model_id: string
  meets_all: boolean
  checks: RequirementCheck[]
  failures: string[]
  missing: MissingRun[]
  score: number | null
  coverage: number
  versus_next?: { model_id: string; entries: SignificanceEntry[]; tie: boolean } | null
}

export type Evaluation = { profile: RequirementsProfile; ranked: RankedModel[] }

export type MatrixQuery = { split: string; rowLimit: string; libraryId: string }

function query(q: MatrixQuery): string {
  const params = new URLSearchParams({ split: q.split })
  if (q.rowLimit) params.set('row_limit', q.rowLimit)
  if (q.libraryId) params.set('library_id', q.libraryId)
  return params.toString()
}

export const getMatrix = (q: MatrixQuery) => api<KpiMatrix>(`/api/matrix?${query(q)}`)
export const matrixExportUrl = (q: MatrixQuery, format: 'csv' | 'json' = 'csv') =>
  apiUrl(`/api/matrix/export?format=${format}&${query(q)}`)
export const getRequirements = () => api<{ profiles: RequirementsProfile[] }>('/api/requirements')
export const saveRequirements = (profile: RequirementsProfile, exists: boolean) =>
  exists
    ? api<RequirementsProfile>(`/api/requirements/${profile.id}`, json('PUT', profile))
    : api<RequirementsProfile>('/api/requirements', json('POST', profile))
export const deleteRequirements = (id: string) =>
  api<{ deleted: boolean }>(`/api/requirements/${id}`, { method: 'DELETE' })
export const evaluateRequirements = (profile: RequirementsProfile, q: MatrixQuery) =>
  api<Evaluation>(`/api/requirements/evaluate?${query(q)}`, json('POST', profile))

export type RunSignificance = {
  metric: string
  n_paired: number
  /** Left minus right. */
  delta: number | null
  ci_low: number | null
  ci_high: number | null
  p_value: number | null
  tie: boolean
}

export type RunDiff = Awaited<ReturnType<typeof compareRuns>> & { significance: RunSignificance | null }

/** Two runs side by side, with paired significance when they are comparable. */
export const diffRuns = (left: string, right: string) => compareRuns(left, right) as Promise<RunDiff>

/** Every leaderboard for one dataset and split: one board per scorer and row count. */
export const getBoards = (datasetId: string, split: string) =>
  api<Leaderboard>(`/api/leaderboard?${new URLSearchParams({ dataset_id: datasetId, split })}`)
