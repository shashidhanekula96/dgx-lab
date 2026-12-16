import type { Page, Route } from '@playwright/test'
import type {
  CompareRunInfo,
  CurvePoint,
  DataIssues,
  Experiment,
  Preflight,
  Preset,
  PresetSummary,
  Recipe,
  StepMetric,
  EvalMetric,
  TrainClasses,
  TrainConfig,
  TrainMetrics,
  TrainOptions,
  TrainResult,
  TrainRunDetail,
  TrainSummary,
  TrainVerdict,
} from '../../src/api/training'

// Fixtures follow the frozen contract in docs/reference/schemas.md ("Training").

export const RUNNING_ID = '20261005T150000Z-aaaa1111'
export const DONE_ID = '20261005T120000Z-bbbb2222'
export const STOPPED_ID = '20261004T090000Z-cccc3333'
export const NEW_ID = '20261005T160000Z-dddd4444'
export const BASE_RUN = '20261005T121500Z-eeee5555'
export const TUNED_RUN = '20261005T121800Z-ffff6666'
export const EXP_ID = '20261005T170000Z-exp00001'
export const NEW_EXP_ID = '20261005T171000Z-exp00002'
export const CURVE_EXP_ID = '20261005T172000Z-exp00003'
export const LR_ID = '20261005T130000Z-lr000001'
export const EXP_RUNS = ['20261005T170100Z-xxxx0001', '20261005T170200Z-xxxx0002', '20261005T170300Z-xxxx0003', '20261005T170400Z-xxxx0004', '20261005T170500Z-xxxx0005']

const LAYA_HYPER = {
  epochs: 2, micro_batch: 8, grad_accum: 8, lr_encoder: 2.5e-5, lr_head: 1e-4, warmup_ratio: 0, scheduler: 'cosine' as const,
  weight_decay: 0.01, grad_clip: 1, max_len: 512, precision: 'bf16' as const, grad_checkpointing: true, eval_every: 0,
  early_stop_patience: 0, save: 'last' as const,
}
const LORA_HYPER = {
  epochs: 3, micro_batch: 4, grad_accum: 4, lr: 2e-4, warmup_ratio: 0.03, scheduler: 'cosine' as const, weight_decay: 0,
  grad_clip: 1, max_len: 1024, precision: 'bf16' as const, grad_checkpointing: true, eval_every: 0, early_stop_patience: 2,
  save: 'best' as const,
}

const DONE_ID_FOR_OPTIONS = '20261005T120000Z-bbbb2222'

export const OPTIONS: TrainOptions = {
  models: [
    { id: 'laya', name: 'Laya', engine: 'laya', trainer: 'laya', methods: ['full'], params_b: 0.3, installed: true, blocker: null },
    { id: 'qwen3-0-6b', name: 'Qwen3 0.6B', engine: 'vllm', trainer: 'lora', methods: ['full', 'lora'], params_b: 0.6, installed: true, blocker: null },
    { id: 'laya-bitext-v2', name: 'laya-bitext-v2', engine: 'laya', trainer: 'laya', methods: ['full'], params_b: 0.3, installed: true, blocker: null, trained_from: { base_model: 'laya', run_id: DONE_ID_FOR_OPTIONS } },
    { id: 'qwen3-8b', name: 'Qwen3 8B', engine: 'vllm', trainer: 'lora', methods: ['lora'], params_b: 8, installed: true, blocker: null },
    { id: 'gemma-big', name: 'Gemma big', engine: 'vllm', trainer: 'lora', methods: ['lora'], params_b: 27, installed: false, blocker: 'Download the weights on Models first' },
  ],
  datasets: [
    { id: 'bitext-category', name: 'Bitext categories', task: 'categorize', train_rows: 12000, trainers: ['laya', 'lora'] },
    { id: 'bitext-extra', name: 'Bitext extras', task: 'categorize', train_rows: 3000, trainers: ['laya', 'lora'] },
    { id: 'dialogsum', name: 'Dialog summaries', task: 'summarize', train_rows: 8000, trainers: ['lora'] },
  ],
  presets: [
    { id: 'quick', name: 'Quick check', description: 'A few minutes on a slice of the data.' },
    { id: 'balanced', name: 'Balanced', description: 'The defaults.' },
    { id: 'thorough', name: 'Thorough', description: 'More passes and a gentler learning rate.' },
  ],
  defaults: {
    laya: { hyper: LAYA_HYPER, laya: { noise_start: 0.4, noise_end: 0.1, group_size: 4, calib_rows: 400 } },
    lora: { hyper: LORA_HYPER, lora: { rank: 16, alpha: 32, dropout: 0.05, targets: 'all-linear', merge: true } },
  },
  limits: {
    epochs: [1, 50], micro_batch: [1, 256], grad_accum: [1, 512], lr: [1e-7, 1e-2], lr_encoder: [1e-7, 1e-2], lr_head: [1e-7, 1e-2],
    warmup_ratio: [0, 0.5], weight_decay: [0, 0.5], grad_clip: [0, 100], max_len: [64, 8192], eval_every: [0, 100000],
    early_stop_patience: [0, 20], val_fraction: [0.02, 0.3], limit: [20, 10000000], rank: [1, 256], alpha: [1, 1024],
    dropout: [0, 0.5], label_smoothing: [0, 0.3], freeze_layers: [0, 48], noise_start: [0.01, 2], noise_end: [0.01, 2], group_size: [2, 32], calib_rows: [10, 5000],
  },
  packages: { peft: '0.13.0', accelerate: '1.0.0', laya: '0.4.0' },
  gpu: { serving: null, scoring: false, training: false },
}

const TRAIN_ROWS = 11400

const RAW_ROWS = 11400

/** Rows each recipe choice takes away from (or adds to) the training rows. */
function recipeDelta(recipe: Recipe | undefined): number {
  const r = recipe ?? {}
  let delta = 0
  if (r.duplicates === 'one') delta -= 721
  if (r.duplicates === 'cap') delta -= 300
  if (r.overlap === 'drop_from_train') delta -= 12
  if (r.balance === 'cap') delta -= 800
  if (r.balance === 'oversample') delta += 600
  return delta
}

export const ISSUES: DataIssues = {
  rows: { train: RAW_ROWS, val: 600 },
  recommended_recipe: { duplicates: 'one', overlap: 'drop_from_train', balance: 'cap', balance_ratio: 3 },
  issues: [
    {
      id: 'duplicates', title: 'Repeated rows', severity: 'warn', count: 721, share: 0.063, recommended: 'one',
      examples: [{ prompt: 'I want to cancel my order', label: 'ORDER' }, { prompt: 'Where is my refund?', label: 'REFUND' }, { prompt: 'Update my billing address', label: 'ACCOUNT' }],
      fixes: [
        { setting: { duplicates: 'one' }, label: 'Keep one copy', removes: 721, adds: 0, rows_after: RAW_ROWS - 721 },
        { setting: { duplicates: 'cap', max_copies: 2 }, label: 'Keep at most 2 copies', removes: 300, adds: 0, rows_after: RAW_ROWS - 300 },
      ],
    },
    {
      id: 'overlap', title: 'Rows also in Test or Gold', severity: 'warn', count: 12, share: 0.001, recommended: 'drop_from_train',
      examples: [{ prompt: 'Cancel order 55', label: 'ORDER' }],
      fixes: [{ setting: { overlap: 'drop_from_train' }, label: 'Remove them from training', removes: 12, adds: 0, rows_after: RAW_ROWS - 12 }],
    },
    {
      id: 'balance', title: 'Uneven labels', severity: 'info', count: 2800, share: 0.25, recommended: 'cap', examples: [],
      fixes: [
        { setting: { balance: 'cap', balance_ratio: 3 }, label: 'Cap the large classes', removes: 800, adds: 0, rows_after: RAW_ROWS - 800 },
        { setting: { balance: 'oversample', balance_ratio: 3 }, label: 'Repeat the small classes', removes: 0, adds: 600, rows_after: RAW_ROWS + 600 },
      ],
    },
    {
      id: 'validation_small', title: 'Little held back for checking', severity: 'info', count: 570, share: 0.05, recommended: 0.1, examples: [],
      fixes: [{ setting: { val_fraction: 0.1 }, label: 'Hold back 10%', removes: 570, adds: 0, rows_after: RAW_ROWS - 570, target: 'data' }],
    },
    {
      id: 'val_classes', title: "Classes missing from validation: 1 label ('CONTACT') has training rows but none held back, so validation cannot show how the model does on them.",
      severity: 'warn', count: 400, share: 0.035, recommended: 'stratified', examples: [],
      fixes: [{ setting: { val_split: 'stratified' }, label: 'Use a stratified split', removes: 3, adds: 0, rows_after: TRAIN_ROWS - 600 - 3, target: 'data' }],
    },
  ],
}

/** What the server would answer for a config. Steps come from the config so edits move the numbers. */
export function preflightFor(config: TrainConfig, preset?: string): Preflight {
  let next = config
  if (preset === 'quick') next = { ...config, data: { ...config.data, limit: 500 }, hyper: { ...config.hyper, epochs: 1 } }
  const raw = next.data.limit ?? RAW_ROWS
  const kept = Math.round(raw * (1 - (next.data.val_fraction - 0.05))) + (next.data.limit == null ? recipeDelta(next.data.recipe) : 0)
  const heldBack = Math.round(raw * next.data.val_fraction)
  // A row limit caps the rows to learn from; the held-back rows come on top of it.
  const rows = next.data.limit == null ? kept - heldBack : next.data.limit
  const effective = next.hyper.micro_batch * next.hyper.grad_accum
  const perEpoch = Math.ceil(rows / effective)
  const total = perEpoch * next.hyper.epochs
  const memory = 6 + next.hyper.micro_batch * 1.5
  const cleaned = next.data.recipe?.overlap === 'drop_from_train'
  return {
    ok: true,
    blockers: [],
    warnings: [{ level: 'info', text: 'Validation is checked once per epoch.' }],
    config: next,
    data: {
      train_rows: rows,
      val_rows: heldBack,
      labels: { ORDER: 3200, REFUND: 2100, ACCOUNT: 1800, INVOICE: 1500, SHIPPING: 1400, FEEDBACK: 1000, CONTACT: 400 },
      imbalance: 8,
      duplicate_share: 0.034,
      leak: { test: cleaned ? 0 : 12, gold: 0 },
      length: { p50: 38, p95: 96, max: 410 },
    },
    estimate: { effective_batch: effective, steps_per_epoch: perEpoch, total_steps: total, memory_gb: memory, gpu_total_gb: 128, fits: memory < 100, time_s: total * 1.5, overhead_s: 60, time_basis: 'measured' },
    baselines: { majority: 0.281, naive_bayes: 0.968, n_train: Math.min(rows, 20000), n_val: heldBack },
  }
}

function summary(id: string, name: string, patch: Partial<TrainSummary>): TrainSummary {
  return {
    id, name, base_model: 'laya', dataset_id: 'bitext-category', method: 'full', trainer: 'laya', state: 'succeeded', phase: 'done',
    step: 400, total_steps: 400, epoch: 2, created_at: '2026-10-05T12:00:00+00:00', finished_at: '2026-10-05T12:10:00+00:00',
    seconds: 600, best: { step: 400, epoch: 2, val_loss: 0.114, val_score: 0.94 }, result_model_id: name, error: null, ...patch,
  }
}

export const CONFIG: TrainConfig = {
  name: 'laya-bitext-v3', base_model: 'laya', dataset_id: 'bitext-category', trainer: 'laya', method: 'full',
  data: { limit: null, val_fraction: 0.05, seed: 1 }, hyper: LAYA_HYPER, laya: { noise_start: 0.4, noise_end: 0.1, group_size: 4, calib_rows: 400 },
}

const PROVENANCE = {
  config_sha: '9f2c1ab07d3e44a1b8c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b',
  dataset_sha256: { train: 'aa11bb22cc33dd44ee55ff66aa11bb22cc33dd44', test: '1122334455667788990011223344556677889900', gold: null },
  base_revision: 'rev-7c3f9d2a1b4e',
  git_commit: 'c67f684aa0b1c2d3e4f5',
  packages: { torch: '2.9.0', transformers: '4.57.0' },
}

/** Loss falls on training; validation turns up over the last checks when `overfit`. */
export function metricsFor(total: number, upTo: number, overfit: boolean): TrainMetrics {
  const steps: StepMetric[] = []
  for (let step = 1; step <= upTo; step += 2) {
    steps.push({
      kind: 'step', t: step * 1.5, step, epoch: Math.floor((step / total) * 2), loss: 1.2 * Math.exp(-step / (overfit ? 60 : 80)) + 0.1 + 0.01 * Math.sin(step),
      lr: 2.5e-5 * (0.5 + 0.5 * Math.cos((Math.PI * step) / total)), grad_norm: 0.6 + 0.1 * Math.sin(step / 7),
      rows_per_s: 118 + 4 * Math.sin(step / 11), gpu_w: 92 + 6 * Math.sin(step / 9), mem_gb: 31.4,
    })
  }
  const evalLosses = overfit ? [0.9, 0.6, 0.55, 0.62, 0.71] : [0.9, 0.5, 0.3, 0.2, 0.114]
  const evals: EvalMetric[] = evalLosses
    .map((val_loss, i) => ({ kind: 'eval' as const, t: (i + 1) * 40 * 1.5, step: (i + 1) * Math.round(total / 10), epoch: i < 3 ? 1 : 2, val_loss, val_score: 0.7 + i * 0.05, metric: 'accuracy' }))
    .filter((e) => e.step <= upTo)
  return { steps, evals }
}

const RESULT: TrainResult = {
  seconds: 600, best: { step: 400, epoch: 2, val_loss: 0.114, val_score: 0.94 }, metric: 'accuracy',
  checkpoints: [{ name: 'step-200', step: 200, best: false, size_mb: 640, val_loss: 0.2 }, { name: 'step-400', step: 400, best: true, size_mb: 640, val_loss: 0.114 }],
  model_id: 'laya-bitext-v3', model_dir: '/lab/models/laya-bitext-v3', adapter_dir: null, notes: ['Temperature fitted on 400 unseen rows.'],
  energy_j: 313200, peak_mem_gb: 38.2, stopped: false,
}

/** Tuned and base on the Test split, labels already weakest first. */
export const CLASSES: TrainClasses = {
  ready: true, labels: true, split: 'test',
  tuned: {
    run_id: TUNED_RUN, model_id: 'laya-bitext-v2', n: 1000, accuracy: 0.943, macro_f1: 0.861,
    labels: [
      { label: 'contact', support: 40, precision: 0.6, recall: 0.45, f1: 0.514 },
      { label: 'feedback', support: 100, precision: 0.82, recall: 0.8, f1: 0.81 },
      { label: 'refund', support: 260, precision: 0.95, recall: 0.97, f1: 0.96 },
      { label: 'order', support: 600, precision: 0.98, recall: 0.99, f1: 0.985 },
    ],
  },
  base: {
    run_id: BASE_RUN, model_id: 'laya', n: 1000, accuracy: 0.862, macro_f1: 0.702,
    labels: [
      { label: 'contact', support: 40, precision: 0.3, recall: 0.2, f1: 0.24 },
      { label: 'feedback', support: 100, precision: 0.7, recall: 0.66, f1: 0.68 },
      { label: 'refund', support: 260, precision: 0.9, recall: 0.92, f1: 0.91 },
      { label: 'order', support: 600, precision: 0.97, recall: 0.98, f1: 0.975 },
    ],
  },
  confused: [
    { true: 'contact', predicted: 'feedback', count: 18 },
    { true: 'feedback', predicted: 'refund', count: 11 },
    { true: 'contact', predicted: '', count: 4 },
  ],
  worst_first: ['contact', 'feedback', 'refund', 'order'],
}

const MADE_MODEL = {
  id: 'laya-bitext-v2', name: 'Laya tuned (laya-bitext-v2)', blocker: null,
  paths: ['/repo/configs/models/laya-bitext-v2.yaml', '/lab/models/laya-bitext-v2'],
}

export type Fake = {
  requests: Array<{ method: string; path: string; body: unknown; query: string }>
  state: Map<string, TrainSummary>
  serving: boolean
  presets: PresetSummary[]
}

const PRESET_SETTINGS: Preset['settings'] = {
  hyper: { epochs: 1, lr_head: 5e-5, optimizer: 'adafactor' } as Preset['settings']['hyper'],
  data: { recipe: { duplicates: 'one' } },
  after: { evaluate: 'gold', keep_checkpoints: 'best' },
}

const REPORT = {
  rows_in: { train: 11872, extra: 0 },
  rows_out: { train: 11000, val: 590 },
  steps: [
    { fix: 'duplicates', setting: 'one', removed: 721, added: 0, examples: [{ prompt: 'I want to cancel my order', label: 'ORDER' }] },
    { fix: 'overlap', setting: 'drop_from_train', removed: 12, added: 0, examples: [] },
    { fix: 'balance', setting: 'oversample', removed: 0, added: 600, examples: [] },
  ],
  classes_before: { ORDER: 3200, REFUND: 2100, CONTACT: 400 },
  classes_after: { ORDER: 3000, REFUND: 2100, CONTACT: 1000 },
}

export const CURVE_POINTS: CurvePoint[] = [
  { fraction: 0.1, rows: 1100, run_id: '', val_loss: 0.4, val_score: 0.81, test_score: 0.8, seconds: 120 },
  { fraction: 0.25, rows: 2750, run_id: '', val_loss: 0.3, val_score: 0.87, test_score: 0.86, seconds: 210 },
  { fraction: 0.5, rows: 5500, run_id: '', val_loss: 0.24, val_score: 0.9, test_score: 0.9, seconds: 380 },
  { fraction: 1, rows: 11000, run_id: '', val_loss: 0.2, val_score: 0.915, test_score: 0.912, seconds: 700 },
].map((point, index) => ({ ...point, run_id: EXP_RUNS[index] }))
export const CURVE_VERDICT = 'Going from 5,500 to 11,000 rows added +1.2 points; the curve is flattening.'

export const LR_CURVE: Array<[number, number]> = Array.from({ length: 40 }, (_, i) => {
  const lr = 10 ** (-7 + (i / 39) * 5)
  const loss = 1.4 - 0.9 * Math.exp(-((Math.log10(lr) + 4.5) ** 2) / 1.2) + (Math.log10(lr) > -3 ? (Math.log10(lr) + 3) ** 2 : 0)
  return [lr, loss]
})

/** Route-mocks the training API, the jobs endpoint and the serve status. Returns the log of calls. */
export async function installTrainingFake(page: Page, opts: { serving?: boolean; experiment?: boolean; lrRun?: boolean } = {}): Promise<Fake> {
  const fake: Fake = {
    requests: [], state: new Map(), serving: Boolean(opts.serving),
    presets: [{ id: 'cheap-sweep', name: 'cheap-sweep', description: 'Short and light', created_at: '2026-10-01T10:00:00+00:00' }],
  }
  const variants = ['rate 5e−5', 'rate 1e−4', 'rate 2e−4', 'rate 4e−4', 'rate 8e−4']
  const experimentRuns = EXP_RUNS.map((id, index) =>
    summary(id, `laya-bitext-x${index + 1}`, {
      experiment_id: EXP_ID, variant: variants[index], created_at: `2026-10-05T17:0${index + 1}:00+00:00`,
      state: index === 4 ? 'running' : 'succeeded', phase: index === 4 ? 'training' : 'done', step: index === 4 ? 100 : 400,
      best: index === 4 ? null : { step: 400, epoch: 2, val_loss: 0.2 - index * 0.03, val_score: 0.9 + index * 0.01 }, seconds: 300 + index * 10,
    }),
  )
  let experimentState: Experiment['state'] = 'running'
  const experiment = (id: string): Experiment => ({
    id, name: 'laya rate check', created_at: '2026-10-05T17:00:00+00:00', state: experimentState, base_config: CONFIG,
    variants: variants.map((label) => ({ label, overrides: {} })), run_ids: EXP_RUNS, current: EXP_RUNS[4], job_id: 'job-exp-1',
    runs: experimentRuns.flatMap((run) => fake.state.get(run.id) ?? []),
  })
  let cleaned = false
  const running = summary(RUNNING_ID, 'laya-bitext-v3', {
    state: 'running', phase: 'training', step: 200, total_steps: 400, epoch: 1, finished_at: null, seconds: 300, best: { step: 120, epoch: 1, val_loss: 0.55, val_score: 0.8 }, result_model_id: null,
  })
  const done = summary(DONE_ID, 'laya-bitext-v2', {})
  const stopped = summary(STOPPED_ID, 'qwen-bitext-lora', { base_model: 'qwen3-0-6b', method: 'lora', trainer: 'lora', state: 'cancelled', phase: 'training', step: 90, total_steps: 300, best: null, result_model_id: null, seconds: 140 })
  for (const item of [running, done, stopped]) fake.state.set(item.id, item)
  if (opts.experiment) for (const item of experimentRuns) fake.state.set(item.id, item)
  if (opts.lrRun) fake.state.set(LR_ID, summary(LR_ID, 'laya-bitext-category-lr-test', { mode: 'lr_find', result_model_id: null, best: null, created_at: '2026-10-05T13:00:00+00:00' }))
  let evaluated = false

  const detail = (id: string): TrainRunDetail => {
    const sum = fake.state.get(id) as TrainSummary
    const isDone = sum.state === 'succeeded'
    return {
      summary: sum,
      config: {
        ...CONFIG, name: sum.name, base_model: sum.base_model, method: sum.method,
        data: { ...CONFIG.data, recipe: { duplicates: 'one', overlap: 'drop_from_train', tidy_whitespace: true } },
        hyper: { ...LAYA_HYPER, optimizer: 'adafactor', label_smoothing: 0.05 },
        after: { evaluate: 'test', keep_checkpoints: 'best' },
      },
      provenance: PROVENANCE,
      status: {
        id, state: sum.state, phase: sum.phase, step: sum.step, total_steps: sum.total_steps, epoch: sum.epoch, created_at: sum.created_at,
        started_at: sum.created_at, finished_at: sum.finished_at, error: null, pid: 4242, best: sum.best, result_model_id: sum.result_model_id, job_id: 'job-train-1',
      },
      result: isDone ? { ...RESULT, model_id: sum.name } : null,
      repro_command: `dgxlab train start --config runs/${id}/config.json`,
      settings_label: 'Full fine-tune · lr 0.0001 · 2 epochs · batch 64',
      data_report: REPORT,
      disk_mb: cleaned ? 640 : 1280,
      lr_find: id === LR_ID ? { curve: LR_CURVE, suggested_lr: 3e-5 } : null,
    }
  }

  const json = (route: Route, body: unknown, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })

  await page.route('**/api/serve', (route) =>
    json(route, { model_id: fake.serving ? 'qwen3-8b' : null, status: fake.serving ? 'ready' : 'idle', serving: fake.serving, load_s: null, job: null, serving_record: { model_id: null } }),
  )
  await page.route('**/api/jobs/*', (route) => {
    const id = route.request().url().split('/').pop() ?? ''
    return json(route, {
      id, kind: id.startsWith('job-lr') ? 'train' : 'sweep', resource: 'gpu', params: {}, status: 'succeeded', progress: { done: 200, total: 200, message: 'Scored both models' }, result: null, error: null,
      created_at: '2026-10-05T12:20:00+00:00', started_at: '2026-10-05T12:20:01+00:00', finished_at: '2026-10-05T12:22:00+00:00', log: [],
    })
  })
  await page.route('**/api/training/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace(/^.*\/api\/training/, '')
    const method = request.method()
    const body = request.postData() ? JSON.parse(request.postData() as string) : null
    fake.requests.push({ method, path, body, query: url.search })
    const run = /^\/runs\/([^/]+)/.exec(path)
    const id = run?.[1] ?? ''
    if (path === '/options') return json(route, OPTIONS)
    if (path === '/preflight') {
      const { preset, ...config } = body as TrainConfig & { preset?: string }
      return json(route, preflightFor(config as TrainConfig, preset))
    }
    if (path === '/data/issues') return json(route, { ...ISSUES, rows: { train: (body as TrainConfig).data.limit ?? RAW_ROWS, val: 600 } })
    if (path === '/data/preview') return json(route, REPORT)
    if (path === '/lr-find') {
      const created = summary(LR_ID, (body as TrainConfig).name, { mode: 'lr_find', state: 'running', step: 0, phase: 'training', best: null, result_model_id: null, finished_at: null })
      fake.state.set(LR_ID, created)
      return json(route, { run: created, job: { id: 'job-lr-1' } })
    }
    if (path === '/presets' && method === 'GET') return json(route, fake.presets)
    if (path === '/presets' && method === 'POST') {
      const made = body as { name: string; description: string }
      const preset = { id: made.name, name: made.name, description: made.description, created_at: '2026-10-05T18:00:00+00:00' }
      fake.presets.push(preset)
      return json(route, preset)
    }
    const presetMatch = /^\/presets\/([^/]+)$/.exec(path)
    if (presetMatch) {
      if (method === 'DELETE') {
        fake.presets = fake.presets.filter((item) => item.id !== presetMatch[1])
        return json(route, { deleted: true })
      }
      const found = fake.presets.find((item) => item.id === presetMatch[1])
      return found ? json(route, { ...found, settings: PRESET_SETTINGS }) : json(route, { detail: 'Unknown preset' }, 404)
    }
    if (path === `/experiments/${CURVE_EXP_ID}/curve`) return json(route, { points: CURVE_POINTS, score: 'test', trend: 'flattening', verdict: CURVE_VERDICT })
    if (path === `/experiments/${CURVE_EXP_ID}`) {
      const labels = CURVE_POINTS.map((point) => `${point.fraction * 100}% (${point.rows.toLocaleString('en-US')} rows)`)
      const runs = CURVE_POINTS.map((point, index) => ({ ...experimentRuns[index], state: 'succeeded' as const, phase: 'done', step: 400, variant: labels[index], seconds: point.seconds }))
      return json(route, {
        id: CURVE_EXP_ID, name: 'laya data check', created_at: '2026-10-05T17:20:00+00:00', state: 'succeeded', base_config: CONFIG,
        variants: labels.map((label, index) => ({ label, overrides: {}, fraction: CURVE_POINTS[index].fraction, rows: CURVE_POINTS[index].rows })),
        run_ids: EXP_RUNS.slice(0, 4), current: null, job_id: 'job-exp-3', runs, learning_curve: { fractions: [0.1, 0.25, 0.5, 1], total_rows: 11000 },
      } satisfies Experiment)
    }
    if (path === '/experiments' && method === 'GET') return json(route, opts.experiment ? [experiment(EXP_ID)] : [])
    if (path === '/experiments' && method === 'POST') return json(route, { experiment: experiment(NEW_EXP_ID), job: { id: 'job-exp-2' } })
    const expMatch = /^\/experiments\/([^/]+)(\/cancel)?$/.exec(path)
    if (expMatch) {
      if (expMatch[2]) {
        experimentState = 'cancelled'
        const last = fake.state.get(EXP_RUNS[4]) as TrainSummary
        fake.state.set(last.id, { ...last, state: 'cancelled' })
      }
      return json(route, experiment(expMatch[1]))
    }
    if (path === '/compare') {
      const ids = (url.searchParams.get('ids') ?? '').split(',')
      const runs: CompareRunInfo[] = ids.map((each) => {
        const sum = fake.state.get(each) as TrainSummary
        const scored = each === EXP_RUNS[1]
        return {
          id: each, name: sum.name, summary: sum, settings_label: 'x', best: sum.best, seconds: sum.seconds, energy_j: 313200, peak_mem_gb: 38.2,
          test: scored ? { value: 0.943, metric: 'accuracy', run_id: TUNED_RUN } : null,
        }
      })
      return json(route, {
        runs,
        diff: [
          { path: 'hyper.lr_head', label: 'Learning rate (head)', values: Object.fromEntries(ids.map((each, i) => [each, 1e-4 * (i + 1)])) },
          { path: 'hyper.optimizer', label: 'Optimizer', values: Object.fromEntries(ids.map((each, i) => [each, i ? 'adafactor' : 'adamw'])) },
        ],
        curves: Object.fromEntries(ids.map((each, i) => [each, metricsFor(400, 400, i === 1)])),
      })
    }
    if (path === '/runs' && method === 'GET') return json(route, [...fake.state.values()])
    if (path === '/runs' && method === 'POST') {
      const created = summary(NEW_ID, (body as { config: TrainConfig }).config.name, { state: 'running', step: 0, phase: 'preparing', best: null, finished_at: null, seconds: 0, result_model_id: null })
      fake.state.set(NEW_ID, created)
      return json(route, { run: created, job: { id: 'job-train-new' } }, 200)
    }
    if (!fake.state.has(id)) return json(route, { detail: 'Unknown training run' }, 404)
    const current = fake.state.get(id) as TrainSummary
    if (path.endsWith('/metrics')) {
      const overfit = id === RUNNING_ID
      return json(route, metricsFor(current.total_steps || 400, Math.max(current.step, 1), overfit))
    }
    if (path.endsWith('/cancel')) {
      fake.state.set(id, { ...current, state: 'cancelled', phase: 'training' })
      return json(route, { run: fake.state.get(id), job: { id: 'job-x' } })
    }
    if (path.endsWith('/resume')) {
      fake.state.set(id, { ...current, state: 'running', phase: 'training' })
      return json(route, { run: fake.state.get(id), job: { id: 'job-x' } })
    }
    if (path.endsWith('/rerun')) return json(route, { run: { ...current, id: NEW_ID, name: `${current.name}-2`, state: 'running' }, job: { id: 'job-x' } })
    if (path.endsWith('/evaluate')) {
      evaluated = true
      return json(route, { job: { id: 'job-eval-1' } })
    }
    if (path.endsWith('/clean')) {
      if (!(body as { preview?: boolean }).preview) cleaned = true
      return json(route, { freed_mb: cleaned && (body as { preview?: boolean }).preview ? 0 : 640, removed: ['step-200'] })
    }
    if (path.includes('/verdict')) {
      const verdict: TrainVerdict = evaluated || id === EXP_RUNS[1]
        ? { ready: true, base: BASE_RUN, tuned: TUNED_RUN, metric: 'accuracy', delta: 0.081, significant: true, p_value: 0.003, text: 'The tuned model is better than the base: accuracy rose from 0.862 to 0.943 on the Test split.' }
        : { ready: false, base: null, tuned: null, metric: null, delta: null, significant: null, p_value: null, text: '' }
      return json(route, verdict)
    }
    if (path.endsWith('/classes')) return json(route, evaluated ? CLASSES : { ready: false, labels: true, reason: 'Score the base and tuned model on test first' })
    if (method === 'DELETE') {
      const model = id === DONE_ID ? MADE_MODEL : null
      const paths = [`/lab/training/${id}`, ...(model && url.searchParams.get('with_model') ? model.paths : [])]
      if (url.searchParams.get('preview')) return json(route, { deleted: false, paths, model })
      fake.state.delete(id)
      return json(route, { deleted: true, paths, model })
    }
    return json(route, detail(id))
  })
  return fake
}
