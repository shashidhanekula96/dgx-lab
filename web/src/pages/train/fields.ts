import type { TrainConfig, TrainOptions } from '../../api'
import type { GlossaryId } from '../../lib/glossary'

export type FieldDef = {
  /** Key inside its block of the config. */
  key: string
  block: 'hyper' | 'laya' | 'lora' | 'after'
  label: string
  term: GlossaryId
  kind: 'number' | 'select' | 'bool' | 'text'
  options?: Array<{ value: string; label: string }>
  step?: number | 'any'
  slider?: boolean
  whole?: boolean
  /** Value shown when the config does not carry the key (round-2 settings). */
  fallback?: FieldValue
  /** For a select: the option that stands for null. */
  nullValue?: string
  /** Hidden when this says no (a control that does not apply to the chosen model). */
  when?: (config: TrainConfig) => boolean
  range?: [number, number]
}

export type FieldGroup = { id: string; title: string; fields: FieldDef[] }

const hyper = (key: string, label: string, term: GlossaryId, extra: Partial<FieldDef> = {}): FieldDef => ({
  key,
  block: 'hyper',
  label,
  term,
  kind: 'number',
  step: 'any',
  ...extra,
})

/** Every control of the training contract, grouped. A field shows only when the config has that key (Laya and chat models differ). */
export const GROUPS: FieldGroup[] = [
  {
    id: 'learning',
    title: 'Learning',
    fields: [
      hyper('lr', 'Learning rate', 'lr'),
      hyper('lr_encoder', 'Learning rate (encoder)', 'lr'),
      hyper('lr_head', 'Learning rate (head)', 'lr'),
      hyper('weight_decay', 'Weight decay', 'weightDecay', { slider: true, step: 0.005 }),
      hyper('grad_clip', 'Gradient clipping', 'gradClip', { step: 0.1 }),
    ],
  },
  {
    id: 'batch',
    title: 'Batch',
    fields: [
      hyper('micro_batch', 'Batch size', 'batchSize', { step: 1, whole: true }),
      hyper('grad_accum', 'Gradient accumulation', 'gradAccum', { step: 1, whole: true }),
      hyper('max_len', 'Max length', 'maxLen', { step: 64, whole: true }),
      hyper('precision', 'Precision', 'precision', {
        kind: 'select',
        options: [
          { value: 'bf16', label: 'bf16 (faster)' },
          { value: 'fp32', label: 'fp32 (exact)' },
        ],
      }),
      hyper('grad_checkpointing', 'Gradient checkpointing', 'gradCheckpointing', { kind: 'bool' }),
    ],
  },
  {
    id: 'schedule',
    title: 'Schedule',
    fields: [
      hyper('epochs', 'Epochs', 'epoch', { step: 1, whole: true }),
      hyper('scheduler', 'Scheduler', 'scheduler', {
        kind: 'select',
        options: [
          { value: 'cosine', label: 'Cosine' },
          { value: 'linear', label: 'Linear' },
          { value: 'constant', label: 'Constant' },
        ],
      }),
      hyper('warmup_ratio', 'Warmup (share of steps)', 'warmup', { slider: true, step: 0.01 }),
    ],
  },
  {
    id: 'evaluation',
    title: 'Evaluation & stopping',
    fields: [
      hyper('eval_every', 'Check validation every (steps, 0 = each epoch)', 'evalEvery', { step: 1, whole: true }),
      hyper('save', 'Keep checkpoint', 'checkpoint', {
        kind: 'select',
        options: [
          { value: 'best', label: 'Best on validation' },
          { value: 'last', label: 'Last' },
        ],
      }),
    ],
  },
  {
    id: 'specific',
    title: 'Laya exploration',
    fields: [
      { key: 'noise_start', block: 'laya', label: 'Exploration noise (start)', term: 'noise', kind: 'number', step: 0.05, slider: true },
      { key: 'noise_end', block: 'laya', label: 'Exploration noise (end)', term: 'noise', kind: 'number', step: 0.05, slider: true },
      { key: 'group_size', block: 'laya', label: 'Group size', term: 'groupSize', kind: 'number', step: 1, whole: true },
      { key: 'calib_rows', block: 'laya', label: 'Calibration rows', term: 'calibRows', kind: 'number', step: 10, whole: true },
    ],
  },
]

export type FieldValue = number | string | boolean | string[] | null | undefined

export function fieldValue(config: TrainConfig, def: FieldDef): FieldValue {
  return (config[def.block] as Record<string, FieldValue> | undefined)?.[def.key] ?? def.fallback
}

export function visibleFields(config: TrainConfig, group: FieldGroup): FieldDef[] {
  return group.fields.filter((def) => fieldValue(config, def) !== undefined)
}

export function setField(config: TrainConfig, def: FieldDef, value: FieldValue): TrainConfig {
  if (def.block === 'after') return { ...config, after: { evaluate: null, keep_checkpoints: 'all', ...config.after, [def.key]: value } as TrainConfig['after'] }
  return { ...config, [def.block]: { ...(config[def.block] as object), [def.key]: value } }
}


const isLaya = (config: TrainConfig) => Boolean(config.laya)
const hasLora = (config: TrainConfig) => Boolean(config.lora)

const num = (block: FieldDef['block'], key: string, label: string, term: GlossaryId, extra: Partial<FieldDef> = {}): FieldDef => ({
  key,
  block,
  label,
  term,
  kind: 'number',
  step: 'any',
  ...extra,
})

export type AdvGroup = { id: string; title: string; applies: (config: TrainConfig) => boolean; fields: FieldDef[] }

/** The round-2 controls, grouped as accordions. A whole group, or a control, is hidden when it does not apply to the chosen model. */
export const ADV_GROUPS: AdvGroup[] = [
  {
    id: 'loss',
    title: 'Loss',
    applies: isLaya,
    fields: [
      num('hyper', 'label_smoothing', 'Label smoothing', 'labelSmoothing', { step: 0.01, slider: true, range: [0, 0.3], fallback: 0 }),
      {
        key: 'class_weights', block: 'hyper', label: 'Class weights', term: 'classWeights', kind: 'select', fallback: 'none',
        options: [{ value: 'none', label: 'Off' }, { value: 'balanced', label: 'Balanced' }],
      },
    ],
  },
  {
    id: 'freeze',
    title: 'What to train',
    applies: isLaya,
    fields: [num('hyper', 'freeze_layers', 'Freeze the first layers', 'layerFreezing', { step: 1, whole: true, range: [0, 48], fallback: 0 })],
  },
  {
    id: 'optimizer',
    title: 'Optimizer',
    applies: () => true,
    fields: [
      {
        key: 'optimizer', block: 'hyper', label: 'Optimizer', term: 'optimizer', kind: 'select', fallback: 'adamw',
        options: [{ value: 'adamw', label: 'AdamW' }, { value: 'adafactor', label: 'Adafactor' }],
      },
      num('hyper', 'adam_beta2', 'Adam beta2', 'adamBeta2', { step: 0.001, range: [0.8, 0.99999], fallback: 0.999, when: (c) => (c.hyper.optimizer ?? 'adamw') === 'adamw' }),
    ],
  },
  {
    id: 'lora',
    title: 'LoRA',
    applies: hasLora,
    fields: [
      num('lora', 'rank', 'Rank', 'rank', { step: 1, whole: true }),
      num('lora', 'alpha', 'Alpha', 'alpha', { step: 1, whole: true }),
      num('lora', 'dropout', 'Dropout', 'dropout', { step: 0.01, slider: true }),
      { key: 'rslora', block: 'lora', label: 'Rank-stabilised scaling (rsLoRA)', term: 'rslora', kind: 'bool', fallback: false },
    ],
  },
  {
    id: 'stopping',
    title: 'Stopping',
    applies: () => true,
    fields: [
      {
        key: 'stop_metric', block: 'hyper', label: 'Judge by', term: 'stopMetric', kind: 'select', fallback: 'val_loss',
        options: [{ value: 'val_loss', label: 'Validation loss' }, { value: 'val_score', label: 'Validation score' }],
      },
      num('hyper', 'min_delta', 'Minimum improvement', 'minDelta', { step: 0.001, range: [0, 1], fallback: 0 }),
      num('hyper', 'early_stop_patience', 'Stop early after (checks, 0 = off)', 'earlyStopping', { step: 1, whole: true }),
    ],
  },
  {
    id: 'after',
    title: 'After training',
    applies: () => true,
    fields: [
      {
        key: 'evaluate', block: 'after', label: 'Score it on', term: 'autoEvaluate', kind: 'select', fallback: null, nullValue: 'none',
        options: [{ value: 'none', label: 'Nothing' }, { value: 'test', label: 'Test' }, { value: 'gold', label: 'Gold' }],
      },
      {
        key: 'keep_checkpoints', block: 'after', label: 'Keep checkpoints', term: 'keepCheckpoints', kind: 'select', fallback: 'all',
        options: [{ value: 'all', label: 'All of them' }, { value: 'best', label: 'Only the best' }],
      },
      { key: 'merge', block: 'lora', label: 'Merge the add-on into the model', term: 'mergeVsAdapter', kind: 'bool', when: hasLora },
    ],
  },
]

/** Fields of an advanced group that show for this config. */
export const advFields = (config: TrainConfig, group: AdvGroup): FieldDef[] =>
  group.applies(config) ? group.fields.filter((def) => (def.when ? def.when(config) : true)) : []

export function targetsText(value: string | string[] | undefined): string {
  if (value === undefined) return '—'
  if (Array.isArray(value)) return value.join(', ')
  return ({ 'all-linear': 'All linear layers', attention: 'Attention', mlp: 'MLP' } as Record<string, string>)[value] ?? value
}

export type Range = { min: number; max: number }

export function rangeOf(limits: TrainOptions['limits'] | undefined, key: string): Range | null {
  const raw = limits?.[key]
  if (!raw) return null
  return Array.isArray(raw) ? { min: raw[0], max: raw[1] } : raw
}

export function numberText(value: number): string {
  return String(Number(value.toPrecision(6)))
}

export function formatField(def: FieldDef, value: FieldValue): string {
  if (value === undefined || value === null) return def.nullValue ? (def.options?.find((o) => o.value === def.nullValue)?.label ?? '—') : '—'
  if (typeof value === 'boolean') return value ? 'On' : 'Off'
  if (Array.isArray(value)) return value.join(', ')
  if (typeof value === 'number') return numberText(value)
  return def.options?.find((option) => option.value === value)?.label ?? String(value)
}

/** Out-of-range numbers and other mistakes found without asking the server. */
export function configProblems(config: TrainConfig, limits: TrainOptions['limits'] | undefined): string[] {
  const problems: string[] = []
  for (const group of GROUPS) {
    for (const def of visibleFields(config, group)) {
      const value = fieldValue(config, def)
      if (def.kind !== 'number') continue
      const range = rangeOf(limits, def.key)
      if (typeof value !== 'number' || Number.isNaN(value)) problems.push(`${def.label} needs a number`)
      else if (range && (value < range.min || value > range.max)) problems.push(`${def.label} must be between ${range.min} and ${range.max}`)
      else if (def.whole && !Number.isInteger(value)) problems.push(`${def.label} must be a whole number`)
    }
  }
  for (const group of ADV_GROUPS) {
    for (const def of advFields(config, group)) {
      const value = fieldValue(config, def)
      if (def.kind !== 'number' || value === undefined) continue
      const range = rangeOf(limits, def.key) ?? (def.range ? { min: def.range[0], max: def.range[1] } : null)
      if (typeof value !== 'number' || Number.isNaN(value)) problems.push(`${def.label} needs a number`)
      else if (range && (value < range.min || value > range.max)) problems.push(`${def.label} must be between ${range.min} and ${range.max}`)
      else if (def.whole && !Number.isInteger(value)) problems.push(`${def.label} must be a whole number`)
    }
  }
  const extras = config.data.extra_datasets ?? []
  if (extras.length > 5) problems.push('Add at most 5 more datasets')
  const { val_fraction: share, limit } = config.data
  const shareRange = rangeOf(limits, 'val_fraction')
  if (shareRange && (share < shareRange.min || share > shareRange.max)) {
    problems.push(`Validation share must be between ${Math.round(shareRange.min * 100)}% and ${Math.round(shareRange.max * 100)}%`)
  }
  const limitRange = rangeOf(limits, 'limit')
  if (limit != null && limitRange && (limit < limitRange.min || limit > limitRange.max)) {
    problems.push(`Rows to use must be between ${limitRange.min} and ${limitRange.max.toLocaleString()}`)
  }
  if (config.laya && config.laya.noise_end > config.laya.noise_start) problems.push('Noise at the end cannot exceed noise at the start')
  return problems
}

const NAME_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/

/** null when fine, otherwise the reason. */
export function nameProblem(name: string, baseModel: string): string | null {
  if (!name) return 'Give the result a name'
  if (!NAME_RE.test(name)) return 'Use lowercase letters, digits, - and _ (up to 64, starting with a letter or digit)'
  if (name === baseModel) return 'Pick a different name from the base model so the base is never overwritten'
  return null
}

export const METHOD_LABEL: Record<string, string> = { full: 'Full fine-tune', lora: 'LoRA' }

/** Fresh config for a model, dataset and method, taking the server's defaults. */
export function buildConfig(
  options: TrainOptions,
  modelId: string,
  datasetId: string,
  method: 'full' | 'lora',
  name: string,
  data?: TrainConfig['data'],
): TrainConfig | null {
  const model = options.models.find((item) => item.id === modelId)
  const defaults = model ? options.defaults[model.trainer === 'stub' ? 'laya' : model.trainer] : undefined
  if (!model || !defaults?.hyper) return null
  const hyper = { ...defaults.hyper }
  if (model.trainer === 'lora' && method === 'full') {
    hyper.lr = 2e-5
    hyper.early_stop_patience = 2
  }
  return {
    name,
    base_model: model.id,
    dataset_id: datasetId,
    trainer: model.trainer,
    method,
    data: data ?? { limit: null, val_fraction: 0.05, seed: 1, sampling: 'proportional' },
    hyper,
    ...(defaults.laya ? { laya: { ...defaults.laya } } : {}),
    ...(model.trainer === 'lora' && method === 'lora' && defaults.lora ? { lora: { ...defaults.lora } } : {}),
  }
}

export function derivedSteps(config: TrainConfig, trainRows: number | null) {
  const effective = config.hyper.micro_batch * config.hyper.grad_accum
  if (trainRows == null || !(effective > 0)) return { effective, perEpoch: null, total: null }
  const perEpoch = Math.max(1, Math.ceil(trainRows / effective))
  return { effective, perEpoch, total: perEpoch * config.hyper.epochs }
}

/** The next name for a run repeated from another: a number is counted up, otherwise -2 is added. */
export function suffixName(name: string): string {
  const match = /^(.*?)(?:-v?(\d+))?$/.exec(name)
  const stem = match?.[1] || name
  const bump = match?.[2] ? `-${name.includes('-v') ? 'v' : ''}${Number(match[2]) + 1}` : '-2'
  return `${stem}${bump}`.slice(0, 64)
}
