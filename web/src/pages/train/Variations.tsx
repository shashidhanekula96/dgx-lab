import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { createExperiment, type ExperimentVariant, type Preflight, type TrainConfig, type TrainOptions } from '../../api'
import { Term } from '../../components/Term'
import { formatDuration } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { lrText } from './lrMath'

const MAX_RUNS = 12
const CURVE_CHOICES = [0.05, 0.1, 0.25, 0.5, 0.75, 1]
const CURVE_DEFAULT = [0.1, 0.25, 0.5, 1]
const percent = (fraction: number) => `${Math.round(fraction * 1000) / 10}%`

/** Time of all the learning-curve runs: each is the fixed part plus the training time scaled to its share of the rows. */
function curveSeconds(estimate: { time_s: number; overhead_s?: number | null }, fractions: number[]): number {
  const fixed = Math.min(estimate.overhead_s ?? 0, estimate.time_s)
  return fractions.reduce((sum, fraction) => sum + fixed + (estimate.time_s - fixed) * fraction, 0)
}
const KEEP_ALL_RECIPE = {
  drop_empty: false, min_chars: 0, tidy_whitespace: false, duplicates: 'keep', near_duplicates: 'keep', conflicts: 'keep', overlap: 'keep', balance: 'none', too_long: 'truncate',
}

type VarKey = 'lr' | 'epochs' | 'rank' | 'seed' | 'optimizer' | 'recipe' | 'start'
type Row = { key: VarKey; text: string; picks: string[] }
type Choice = { label: string; overrides: Record<string, unknown> }

const NAMES: Record<VarKey, string> = {
  lr: 'Learning rate', epochs: 'Epochs', rank: 'Rank', seed: 'Seed', optimizer: 'Optimizer', recipe: 'Data fixes', start: 'Start from',
}

const merge = (a: Record<string, unknown>, b: Record<string, unknown>): Record<string, unknown> => {
  const out: Record<string, unknown> = { ...a }
  for (const [key, value] of Object.entries(b)) {
    const prior = out[key]
    out[key] = value && typeof value === 'object' && !Array.isArray(value) && prior && typeof prior === 'object' ? merge(prior as Record<string, unknown>, value as Record<string, unknown>) : value
  }
  return out
}

const numbersOf = (text: string) => text.split(/[,\s]+/).filter(Boolean).map(Number)

function applicable(config: TrainConfig, options: TrainOptions): VarKey[] {
  const keys: VarKey[] = ['lr', 'epochs', 'seed', 'optimizer']
  if (config.lora) keys.splice(2, 0, 'rank')
  if (config.data.recipe && Object.keys(config.data.recipe).length) keys.push('recipe')
  if (options.models.filter((item) => item.installed && !item.blocker && item.trainer === config.trainer).length > 1) keys.push('start')
  return keys
}

/** The values of one row as choices, or null while the row is not valid. */
function choicesOf(row: Row, config: TrainConfig, options: TrainOptions): Choice[] | null {
  if (row.key === 'recipe') return [{ label: 'Data fixes on', overrides: {} }, { label: 'Data fixes off', overrides: { data: { recipe: KEEP_ALL_RECIPE } } }]
  if (row.key === 'optimizer') return row.picks.length >= 2 ? row.picks.map((value) => ({ label: value === 'adamw' ? 'AdamW' : 'Adafactor', overrides: { hyper: { optimizer: value } } })) : null
  if (row.key === 'start') {
    const names = new Map(options.models.map((item) => [item.id, item.name]))
    return row.picks.length >= 2 && row.picks.length <= 4 ? row.picks.map((value) => ({ label: `from ${names.get(value) ?? value}`, overrides: { base_model: value } })) : null
  }
  const values = numbersOf(row.text)
  const unique = new Set(values)
  const whole = row.key !== 'lr'
  const ok = values.length >= 2 && values.length <= 4 && unique.size === values.length && values.every((v) => Number.isFinite(v) && (row.key === 'lr' ? v > 0 : v >= (row.key === 'seed' ? 0 : 1)) && (!whole || Number.isInteger(v)))
  if (!ok) return null
  return values.map((v) => {
    if (row.key === 'lr') {
      const ratio = config.hyper.lr_head && config.hyper.lr_encoder ? config.hyper.lr_encoder / config.hyper.lr_head : 0.25
      const hyper = config.lora || config.hyper.lr !== undefined ? { lr: v } : { lr_head: v, lr_encoder: Number((v * ratio).toPrecision(3)) }
      return { label: `rate ${lrText(v)}`, overrides: { hyper } }
    }
    if (row.key === 'epochs') return { label: `${v} epochs`, overrides: { hyper: { epochs: v } } }
    if (row.key === 'rank') return { label: `rank ${v}`, overrides: { lora: { rank: v } } }
    return { label: `seed ${v}`, overrides: { data: { seed: v } } }
  })
}

/** Run the same setup several times with a few things changed. The normal single Start stays the main button. */
export function Variations({ config, options, preflight, blocked }: { config: TrainConfig; options: TrainOptions; preflight: Preflight | null; blocked: boolean }) {
  const navigate = useNavigate()
  const [mode, setMode] = useState<'grid' | 'seeds' | 'curve'>('grid')
  const [fractions, setFractions] = useState<number[]>(CURVE_DEFAULT)
  const [rows, setRows] = useState<Row[]>([])
  const [seeds, setSeeds] = useState(3)
  const [name, setName] = useState(`${config.name}-variations`.slice(0, 64))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const available = applicable(config, options)
  const sameTrainer = options.models.filter((item) => item.installed && !item.blocker && item.trainer === config.trainer)

  const plan = useMemo(() => {
    if (mode === 'seeds') return { count: seeds, variants: null as ExperimentVariant[] | null, invalid: null as string | null }
    if (mode === 'curve') return { count: fractions.length, variants: null, invalid: fractions.length < 2 ? 'Pick at least 2 sizes.' : null }
    if (rows.length === 0) return { count: 0, variants: null, invalid: null }
    const lists = rows.map((row) => choicesOf(row, config, options))
    if (lists.some((list) => list === null)) return { count: 0, variants: null, invalid: 'Give 2 to 4 different values for each setting.' }
    const product = (lists as Choice[][]).reduce<Choice[]>(
      (acc, list) => acc.flatMap((left) => list.map((right) => ({ label: left.label ? `${left.label}, ${right.label}` : right.label, overrides: merge(left.overrides, right.overrides) }))),
      [{ label: '', overrides: {} }],
    )
    return { count: product.length, variants: product.map((item) => ({ label: item.label, overrides: item.overrides })), invalid: null }
  }, [mode, rows, seeds, fractions, config, options])

  const tooMany = plan.count > MAX_RUNS
  const total = !preflight ? null : mode === 'curve' ? curveSeconds(preflight.estimate, fractions) : preflight.estimate.time_s * plan.count
  const trainRows = preflight?.data.train_rows ?? null
  const canStart = !busy && !blocked && !plan.invalid && plan.count >= 2 && !tooMany && Boolean(name.trim())

  const setRow = (index: number, patch: Partial<Row>) => setRows(rows.map((row, i) => (i === index ? { ...row, ...patch } : row)))
  const free = available.filter((key) => !rows.some((row) => row.key === key))

  async function start() {
    if (!canStart) return
    setBusy(true)
    setError(null)
    try {
      const base = { name: name.trim(), config }
      const res = await createExperiment(
        mode === 'seeds' ? { ...base, seeds: Array.from({ length: seeds }, (_, i) => config.data.seed + i) }
          : mode === 'curve' ? { ...base, learning_curve: { fractions } }
            : { ...base, variants: plan.variants ?? [] },
      )
      navigate(`/train/experiments/${res.experiment.id}`)
    } catch (err) {
      setError(errorMessage(err))
      setBusy(false)
    }
  }

  return (
    <details className="panel train-card train-variations">
      <summary><strong>Try variations</strong> <span className="muted">Run the same setup several times with a change.</span></summary>
      <div className="train-variations-body">
        <div className="train-segment" role="group" aria-label="Kind of experiment">
          <button type="button" className={mode === 'grid' ? 'btn active' : 'btn'} aria-pressed={mode === 'grid'} onClick={() => setMode('grid')}>Change settings</button>
          <button type="button" className={mode === 'seeds' ? 'btn active' : 'btn'} aria-pressed={mode === 'seeds'} onClick={() => setMode('seeds')}>Repeat with seeds</button>
          <button type="button" className={mode === 'curve' ? 'btn active' : 'btn'} aria-pressed={mode === 'curve'} onClick={() => setMode('curve')}>Learning curve</button>
          <Term id="gridVsSeeds">What is the difference?</Term>
        </div>
        {mode === 'curve' ? (
          <div className="train-field">
            <div className="train-field-label"><Term id="learningCurve">Sizes to try</Term></div>
            <div className="train-var-picks" role="group" aria-label="Sizes to try">
              {CURVE_CHOICES.map((fraction) => (
                <label key={fraction} className="train-switch">
                  <input type="checkbox" checked={fractions.includes(fraction)} onChange={(event) => setFractions(event.target.checked ? [...fractions, fraction].sort((a, b) => a - b) : fractions.filter((item) => item !== fraction))} />
                  <span>{percent(fraction)}{trainRows != null ? ` (${Math.round(fraction * trainRows).toLocaleString()} rows)` : ''}</span>
                </label>
              ))}
            </div>
            <span className="train-hint">The same setup on a share of the training rows. Every run is checked on the same held-back rows and scored on the Test split when it finishes, so you can see whether more data still helps.</span>
            {plan.invalid ? <p className="train-hint bad">{plan.invalid}</p> : null}
          </div>
        ) : mode === 'seeds' ? (
          <div className="train-field">
            <div className="train-field-label"><Term id="seedVariance">Repeats</Term></div>
            <input type="number" aria-label="Number of repeats" min={2} max={5} step={1} value={seeds} onChange={(event) => setSeeds(Math.min(5, Math.max(2, Math.round(Number(event.target.value)) || 2)))} />
            <span className="train-hint">2 to 5 runs, identical except for the seed.</span>
          </div>
        ) : (
          <>
            {rows.map((row, index) => (
              <div key={row.key} className="train-var-row">
                <strong>{NAMES[row.key]}</strong>
                {row.key === 'recipe' ? <span className="muted">Compares your data fixes with none.</span> : null}
                {row.key === 'optimizer' || row.key === 'start' ? (
                  <div className="train-var-picks" role="group" aria-label={`${NAMES[row.key]} values`}>
                    {(row.key === 'optimizer' ? [['adamw', 'AdamW'], ['adafactor', 'Adafactor']] : sameTrainer.map((item) => [item.id, item.name])).map(([value, label]) => (
                      <label key={value} className="train-switch">
                        <input type="checkbox" checked={row.picks.includes(value)} onChange={(event) => setRow(index, { picks: event.target.checked ? [...row.picks, value] : row.picks.filter((item) => item !== value) })} />
                        <span>{label}</span>
                      </label>
                    ))}
                  </div>
                ) : null}
                {row.key !== 'recipe' && row.key !== 'optimizer' && row.key !== 'start' ? (
                  <input type="text" aria-label={`${NAMES[row.key]} values`} placeholder={row.key === 'lr' ? '5e-5, 1e-4' : row.key === 'rank' ? '8, 16' : row.key === 'epochs' ? '2, 4' : '1, 2, 3'} value={row.text} onChange={(event) => setRow(index, { text: event.target.value })} />
                ) : null}
                <button type="button" className="btn" aria-label={`Remove ${NAMES[row.key]}`} onClick={() => setRows(rows.filter((_, i) => i !== index))}>Remove</button>
              </div>
            ))}
            {free.length ? (
              <div className="train-var-add">
                <span className="muted">Add a setting to vary:</span>
                {free.map((key) => (
                  <button key={key} type="button" className="btn" onClick={() => setRows([...rows, { key, text: '', picks: [] }])}>{NAMES[key]}</button>
                ))}
              </div>
            ) : null}
            {plan.invalid ? <p className="train-hint bad">{plan.invalid}</p> : null}
          </>
        )}
        <div className="train-var-summary" role="status" aria-label="Experiment size">
          <span><b>{plan.count}</b> {plan.count === 1 ? 'run' : 'runs'}</span>
          <span>{total != null && plan.count ? `about ${formatDuration(total)} in total` : 'time unknown'}</span>
          {tooMany ? <span className="train-hint bad">That is more than {MAX_RUNS} runs. Remove a value or a setting.</span> : null}
        </div>
        <div className="train-field">
          <div className="train-field-label"><Term id="experiment">Experiment name</Term></div>
          <input type="text" aria-label="Experiment name" value={name} onChange={(event) => setName(event.target.value)} />
        </div>
        {error ? <div className="banner">{error}</div> : null}
        <button type="button" className="btn" disabled={!canStart} onClick={() => void start()}>Start experiment</button>
      </div>
    </details>
  )
}
