import { api, errorDetail, json } from './core'
import type { Job } from './jobs'

export type TrainMethod = 'full' | 'lora'
export type TrainState = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled' | 'interrupted'
export type TrainPhase = 'preparing' | 'training' | 'evaluating' | 'saving' | 'merging' | 'registering' | 'done'
export type EvalSplit = 'test' | 'gold'

/** Optional numbers are present only for the trainer that uses them (lr for chat models, lr_encoder and lr_head for Laya). */
export type TrainHyper = {
  epochs: number
  micro_batch: number
  grad_accum: number
  lr?: number
  lr_encoder?: number
  lr_head?: number
  warmup_ratio: number
  scheduler: 'cosine' | 'linear' | 'constant' | 'lr_range'
  weight_decay: number
  grad_clip: number
  max_len: number
  precision: 'bf16' | 'fp32'
  grad_checkpointing: boolean
  eval_every: number
  early_stop_patience: number
  save: 'best' | 'last'
  /** Round 2. Absent means the default. */
  optimizer?: 'adamw' | 'adafactor'
  adam_beta2?: number
  stop_metric?: 'val_loss' | 'val_score'
  min_delta?: number
  /** Laya only. */
  label_smoothing?: number
  class_weights?: 'none' | 'balanced'
  freeze_layers?: number
}

export type RecipeDuplicates = 'keep' | 'one' | 'cap'
/** Every key is optional; the defaults keep every row as it is. */
export type Recipe = {
  drop_empty?: boolean
  min_chars?: number
  tidy_whitespace?: boolean
  duplicates?: RecipeDuplicates
  max_copies?: number
  near_duplicates?: 'keep' | 'one'
  conflicts?: 'keep' | 'drop' | 'majority'
  overlap?: 'keep' | 'drop_from_train'
  balance?: 'none' | 'cap' | 'oversample'
  balance_ratio?: number
  too_long?: 'truncate' | 'drop'
}

export type ValSplit = 'random' | 'stratified'
export type TrainSampling = 'proportional' | 'balanced'
export type ExtraDataset ={ dataset_id: string; limit: number | null; weight: number }
export type TrainAfter = { evaluate: EvalSplit | null; keep_checkpoints: 'all' | 'best' }
export type LrFindSettings = { lr_find_steps: number; lr_find_min: number; lr_find_max: number }

export type TrainLaya = { noise_start: number; noise_end: number; group_size: number; calib_rows: number }
export type TrainLora = { rank: number; alpha: number; dropout: number; targets: string | string[]; merge: boolean; rslora?: boolean }

export type TrainConfig = {
  name: string
  base_model: string
  dataset_id: string
  trainer?: string
  method: TrainMethod
  mode?: 'train' | 'lr_find'
  /** val_split: absent means random. */
  data: { limit: number | null; val_fraction: number; seed: number; val_split?: ValSplit; sampling?: TrainSampling; recipe?: Recipe; extra_datasets?: ExtraDataset[]; fixed_val?: boolean }
  hyper: TrainHyper
  laya?: TrainLaya
  lora?: TrainLora
  after?: TrainAfter
  lr_find?: LrFindSettings
}

export type TrainOptions = {
  models: Array<{
    id: string
    name: string
    engine: string
    trainer: string
    methods: TrainMethod[]
    params_b: number
    installed: boolean
    blocker: string | null
    /** Set on models this lab trained. */
    trained_from?: { base_model: string; run_id?: string; dataset_id?: string; method?: string } | null
  }>
  datasets: Array<{ id: string; name: string; task: string; train_rows: number; trainers: string[] }>
  presets: Array<{ id: string; name: string; description: string }>
  defaults: Record<string, Partial<TrainConfig>>
  /** [min, max] per setting name. */
  limits: Record<string, [number, number] | { min: number; max: number }>
  packages: Record<string, string | null>
  gpu: { serving: boolean | string | null; scoring: boolean; training: boolean }
}

export type PreflightWarning = { level: 'info' | 'warn' | 'block'; text: string }

export type PreflightData = {
  train_rows: number
  val_rows: number
  labels: Record<string, number>
  imbalance: number
  duplicate_share: number
  leak: { test: number; gold: number }
  length: { p50: number; p95: number; max: number }
}

export type PreflightEstimate = {
  effective_batch: number
  steps_per_epoch: number
  total_steps: number
  memory_gb: number
  gpu_total_gb?: number | null
  fits: boolean | null
  time_s: number
  overhead_s?: number | null
  time_basis: 'measured' | 'heuristic'
}

export type DataExample = { prompt: string; label?: string | null }
export type IssueFix = {
  setting: Record<string, string | number | boolean>
  label: string
  removes: number
  adds: number
  rows_after: number
  /** 'data' fixes change the validation share instead of a recipe key. */
  target?: 'recipe' | 'data'
  recommended?: boolean
}
export type DataIssue = {
  id: string
  title: string
  severity: 'info' | 'warn'
  count: number
  share: number
  examples: DataExample[]
  recommended: string | number | boolean | null
  fixes: IssueFix[]
}
export type DataIssues = { issues: DataIssue[]; recommended_recipe: Recipe; rows: { train: number; val: number } }

export type DataReportStep = { fix: string; setting: string | number | boolean; removed: number; added: number; examples: DataExample[] }
export type DataReport = {
  rows_in: { train: number; extra: number }
  rows_out: { train: number; val: number }
  sampling?: { mode: TrainSampling; requested: number | null; selected: number; classes: Record<string, number> }
  steps: DataReportStep[]
  classes_before: Record<string, number>
  classes_after: Record<string, number>
}

/** Accuracies on the validation rows of two CPU models learned from the training rows (categorize and route only). */
export type Baselines = { majority: number; naive_bayes: number; n_train: number; n_val: number }

export type Preflight = {
  issues?: DataIssues
  data_report?: DataReport | null
  baselines?: Baselines | null
  ok: boolean
  blockers: string[]
  warnings: PreflightWarning[]
  config: TrainConfig
  data: PreflightData
  estimate: PreflightEstimate
}

export type TrainBest = { step: number; epoch: number; val_loss: number | null; val_score: number | null }

export type TrainSummary = {
  id: string
  name: string
  base_model: string
  dataset_id: string
  method: TrainMethod
  trainer: string
  state: TrainState
  phase: TrainPhase | null
  step: number
  total_steps: number
  epoch: number
  created_at: string
  finished_at: string | null
  seconds: number | null
  best: TrainBest | null
  result_model_id: string | null
  error: string | null
  mode?: 'train' | 'lr_find'
  experiment_id?: string | null
  variant?: string | null
}

export type TrainStatus = {
  id: string
  state: TrainState
  phase: TrainPhase | null
  step: number
  total_steps: number
  epoch: number
  created_at: string
  started_at: string | null
  finished_at: string | null
  error: string | null
  pid: number | null
  best: TrainBest | null
  result_model_id: string | null
  job_id: string | null
}

export type TrainCheckpoint = { name: string; step: number; best: boolean; size_mb: number; val_loss?: number }

export type TrainResult = {
  seconds: number
  best: TrainBest | null
  metric: string
  checkpoints: TrainCheckpoint[]
  model_id: string | null
  model_dir: string | null
  adapter_dir: string | null
  notes: string[]
  energy_j: number | null
  peak_mem_gb: number | null
  stopped: boolean
  after?: { evaluate_job_id: string | null }
}

export type TrainProvenance = {
  config_sha: string
  dataset_sha256: Record<string, string | null>
  base_revision: string | null
  git_commit: string | null
  packages: Record<string, string>
}

export type TrainRunDetail = {
  summary: TrainSummary
  config: TrainConfig
  provenance: TrainProvenance
  status: TrainStatus
  result: TrainResult | null
  repro_command: string
  settings_label: string
  data_report?: DataReport | null
  disk_mb?: number | null
  lr_find?: LrFindResult | null
}

export type LrFindResult = { curve: Array<[number, number]>; suggested_lr: number | null }

export type StepMetric = {
  kind: 'step'
  t: number
  step: number
  epoch: number
  loss: number
  lr: number
  grad_norm?: number
  tokens_per_s?: number
  rows_per_s?: number
  gpu_w?: number
  mem_gb?: number
}

export type EvalMetric = {
  kind: 'eval'
  t: number
  step: number
  epoch: number
  val_loss?: number
  val_score?: number
  metric: string
}

export type TrainMetrics = { steps: StepMetric[]; evals: EvalMetric[] }

export type TrainVerdict = {
  ready: boolean
  /** The scored run of the base and of the tuned model: a run id, or an object holding it. */
  base: string | { run_id?: string } | null
  tuned: string | { run_id?: string } | null
  metric: string | null
  delta: number | null
  significant: boolean | null
  p_value: number | null
  text: string
}

export type ClassScore = { label: string; support: number; precision: number; recall: number; f1: number }
export type ClassSide = { run_id: string; model_id: string; n: number; accuracy: number; macro_f1: number; labels: ClassScore[] }
/** Per-class report of the tuned and base scores the verdict uses. Only for categorize and route datasets. */
export type TrainClasses =
  /** `labels` is false when the dataset's task has no labels, so there is nothing to show. */
  | { ready: false; labels: boolean; reason: string }
  | {
      ready: true
      labels: true
      split: EvalSplit
      tuned: ClassSide
      base: ClassSide
      /** The tuned model's most common mistakes; an empty `predicted` is an answer that was not a label. */
      confused: Array<{ true: string; predicted: string; count: number }>
      worst_first: string[]
    }

export type TrainMadeModel = { id: string; name: string; paths: string[]; blocker: string | null }
export type TrainDeleted = { deleted: boolean; paths: string[]; model: TrainMadeModel | null }

export type TrainStarted = { run: TrainSummary; job: Job }

const base = '/api/training'
const run = (id: string) => `${base}/runs/${encodeURIComponent(id)}`

async function send<T>(path: string, method: string, body?: unknown): Promise<T> {
  try {
    return await api<T>(path, json(method, body))
  } catch (err) {
    throw errorDetail(err)
  }
}

export const getTrainOptions = () => api<TrainOptions>(`${base}/options`)
/** The body is the config, plus an optional preset id that is applied on top of it. */
export const preflightTraining = (config: TrainConfig, preset?: string) =>
  send<Preflight>(`${base}/preflight`, 'POST', preset ? { ...config, preset } : config)
export const startTraining = (config: TrainConfig, stopServer = false) =>
  send<TrainStarted>(`${base}/runs`, 'POST', { config, stop_server: stopServer })
export const getTrainRuns = () => api<TrainSummary[]>(`${base}/runs`)
export const getTrainRun = (id: string) => api<TrainRunDetail>(run(id))
export const getTrainMetrics = (id: string) => api<TrainMetrics>(`${run(id)}/metrics`)
export const cancelTraining = (id: string) => send<TrainStarted>(`${run(id)}/cancel`, 'POST')
export const resumeTraining = (id: string, stopServer = false) =>
  send<TrainStarted>(`${run(id)}/resume`, 'POST', { stop_server: stopServer })
export const rerunTraining = (id: string) => send<TrainStarted>(`${run(id)}/rerun`, 'POST')
export const evaluateTraining = (id: string, split: EvalSplit, rows?: number) =>
  send<{ job: Job }>(`${run(id)}/evaluate`, 'POST', rows ? { split, rows } : { split })
export const getTrainVerdict = (id: string, split: EvalSplit) =>
  api<TrainVerdict>(`${run(id)}/verdict?split=${split}`)
export const getTrainClasses = (id: string, split: EvalSplit) => api<TrainClasses>(`${run(id)}/classes?split=${split}`)
/** `model` is the model this run registered (null when there is none); its paths are in `paths` only with `withModel`. */
export const previewDeleteTraining = (id: string, withModel = false) =>
  api<TrainDeleted>(`${run(id)}?preview=true${withModel ? '&with_model=true' : ''}`, { method: 'DELETE' })
export const deleteTraining = (id: string, withModel = false) =>
  api<TrainDeleted>(`${run(id)}${withModel ? '?with_model=true' : ''}`, { method: 'DELETE' })

export const trainActive = (state: TrainState | undefined | null) => state === 'queued' || state === 'running'

// Round 2 -----------------------------------------------------------------

export const dataIssues = (config: TrainConfig) => send<DataIssues>(`${base}/data/issues`, 'POST', config)
export const dataPreview = (config: TrainConfig) => send<DataReport>(`${base}/data/preview`, 'POST', { config })

export type ExperimentVariant = { label: string; overrides: Partial<TrainConfig> | Record<string, unknown>; fraction?: number; rows?: number }
export type Experiment = {
  id: string
  name: string
  created_at: string
  state: TrainState
  base_config: TrainConfig
  variants: ExperimentVariant[]
  run_ids: string[]
  current: string | null
  job_id: string | null
  runs?: TrainSummary[]
  learning_curve?: { fractions: number[]; total_rows: number }
}
export type ExperimentRequest = { name: string; config: TrainConfig } & (
  | { variants: ExperimentVariant[] }
  | { grid: Record<string, unknown[]> }
  | { seeds: number[] }
  | { learning_curve: { fractions: number[] } }
)
export const createExperiment = (body: ExperimentRequest) => send<{ experiment: Experiment; job: Job }>(`${base}/experiments`, 'POST', body)
export const getExperiments = () => api<Experiment[]>(`${base}/experiments`)
export const getExperiment = (id: string) => api<Experiment>(`${base}/experiments/${encodeURIComponent(id)}`)
export type CurvePoint = { fraction: number; rows: number; run_id: string; val_loss: number | null; val_score: number | null; test_score: number | null; seconds: number | null }
export type LearningCurve = { points: CurvePoint[]; score: 'test' | 'validation'; trend: 'rising' | 'flattening' | null; verdict: string }
export const getExperimentCurve = (id: string) => api<LearningCurve>(`${base}/experiments/${encodeURIComponent(id)}/curve`)
export const cancelExperiment = (id: string) => send<Experiment>(`${base}/experiments/${encodeURIComponent(id)}/cancel`, 'POST')

export type PresetSummary = { id: string; name: string; description: string; created_at: string }
export type Preset = { id: string; name: string; description: string; settings: Partial<Pick<TrainConfig, 'hyper' | 'laya' | 'lora' | 'after'>> & { data?: { recipe?: Recipe; extra_datasets?: ExtraDataset[] } } }
export const listPresets = () => api<PresetSummary[]>(`${base}/presets`)
export const getPreset = (id: string) => api<Preset>(`${base}/presets/${encodeURIComponent(id)}`)
export const savePreset = (name: string, description: string, config: TrainConfig) =>
  send<PresetSummary>(`${base}/presets`, 'POST', { name, description, config })
export const deletePreset = (id: string) => send<{ deleted: boolean }>(`${base}/presets/${encodeURIComponent(id)}`, 'DELETE')

export type CompareRunInfo = {
  id: string
  name: string
  summary: TrainSummary
  settings_label: string
  best: TrainBest | null
  seconds: number | null
  energy_j: number | null
  peak_mem_gb: number | null
  test: { value: number; metric: string; run_id: string } | null
}
export type CompareDiffRow = { path: string; label: string; values: Record<string, unknown> }
export type TrainCompare = { runs: CompareRunInfo[]; diff: CompareDiffRow[]; curves: Record<string, TrainMetrics> }
export const compareTrainRuns = (ids: string[]) => api<TrainCompare>(`${base}/compare?ids=${ids.map(encodeURIComponent).join(',')}`)

export const cleanRun = (id: string, preview: boolean) => send<{ freed_mb: number; removed: string[] }>(`${run(id)}/clean`, 'POST', { preview })
export const lrFind = (config: TrainConfig) => send<TrainStarted>(`${base}/lr-find`, 'POST', config)
