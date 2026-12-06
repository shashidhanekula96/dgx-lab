import { useState } from 'react'
import {
  DATASET_TASKS,
  createDataset,
  inspectDatasetSource,
  type DatasetTask,
  type FieldMap,
  type InspectResult,
  type NewDatasetCard,
} from '../api'
import { SPLITS, SPLIT_HINT, errorMessage } from '../lib/terms'

const FIELD_KEYS: Record<DatasetTask, Array<keyof FieldMap>> = {
  categorize: ['text', 'label'],
  route: ['text', 'label'],
  probability: ['text', 'label'],
  extract: ['context', 'question', 'answer'],
  summarize: ['text', 'answer'],
  instruct: ['text', 'answer'],
  toolcall: ['text', 'answer'],
}

const DEFAULT_PROMPT: Record<DatasetTask, string> = {
  categorize: 'Reply with exactly one category from: {labels}.\n\n{text}',
  route: 'Reply with only the label from: {labels}.\n\n{text}',
  probability: 'Reply with a probability between 0 and 1.\n\n{text}',
  extract: 'Answer with the shortest span from the context.\n\nContext: {context}\n\nQuestion: {question}',
  summarize: 'Summarize in one sentence.\n\n{text}',
  instruct: '{text}',
  toolcall: '{text}',
}

const EMPTY_FIELDS: FieldMap = { text: null, label: null, context: null, question: null, answer: null }

function cell(value: unknown): string {
  if (value == null) return ''
  return typeof value === 'string' ? value : JSON.stringify(value)
}

function renderPreview(template: string, values: Record<string, string>): string {
  return template.replace(/\{(labels|text|context|question|answer)\}/g, (_, key: string) => values[key] ?? '')
}

const RATIO_ORDER = [...SPLITS].reverse()

/** "hf:fancyzhx/ag_news" -> "ag-news". */
function slug(source: string): string {
  const name = source.split(/[/:]/).pop() ?? ''
  return name.replace(/\.[a-z]+$/i, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64)
}

export function AddDatasetPanel({ onSaved }: { onSaved: (id: string) => void }) {
  const [source, setSource] = useState('hf:')
  const [config, setConfig] = useState('')
  const [inspected, setInspected] = useState<InspectResult | null>(null)
  const [task, setTask] = useState<DatasetTask>('categorize')
  const [fields, setFields] = useState<FieldMap>(EMPTY_FIELDS)
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT.categorize)
  const [labelNames, setLabelNames] = useState('')
  const [hfSplits, setHfSplits] = useState<string[]>(['train'])
  const [ratios, setRatios] = useState({ train: 0.8, test: 0.1, gold: 0.1 })
  const [sample, setSample] = useState('')
  const [seed, setSeed] = useState('1')
  const [id, setId] = useState('')
  const [name, setName] = useState('')
  const [license, setLicense] = useState('unspecified')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const isHf = source.startsWith('hf:')
  const configs = inspected ? [...new Set(inspected.splits.map((item) => item.config))] : []
  const splitChoices = inspected?.splits.filter((item) => item.config === (config || configs[0])) ?? []
  const ratioSum = ratios.train + ratios.test + ratios.gold
  const ratioOk = Math.abs(ratioSum - 1) <= 1e-6
  const names = labelNames.split(',').map((item) => item.trim()).filter(Boolean)
  const first = inspected?.rows[0]
  const labelValues = first && fields.label ? [...new Set(inspected.rows.map((row) => cell(row[fields.label ?? ''])))] : []
  const previewValues: Record<string, string> = { labels: (names.length ? names : labelValues).join(', ') }
  for (const key of FIELD_KEYS[task]) {
    const column = fields[key]
    if (first && column) previewValues[key] = cell(first[column])
  }
  const mapped = FIELD_KEYS[task].every((key) => fields[key])

  async function run(action: () => Promise<void>) {
    setBusy(true)
    setError(null)
    try {
      await action()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const inspect = () =>
    run(async () => {
      const next = await inspectDatasetSource(source.trim(), config.trim() || undefined)
      setInspected(next)
      if (!id) setId(slug(source))
      const firstConfig = next.splits[0]?.config
      if (firstConfig && !config) setConfig(firstConfig)
      const split = next.splits.find((item) => item.config === (config || firstConfig))
      if (split) setHfSplits([split.split])
    })

  function pickTask(next: DatasetTask) {
    setTask(next)
    setFields(EMPTY_FIELDS)
    setPrompt(DEFAULT_PROMPT[next])
  }

  function card(): NewDatasetCard {
    const parsedSample = sample.trim() ? Number(sample) : null
    return {
      id: id.trim(),
      name: name.trim() || id.trim(),
      task,
      license: license.trim() || 'unspecified',
      source: source.trim(),
      local_dir: id.trim(),
      build: {
        source: source.trim(),
        ...(isHf ? { config: config.trim() || undefined, hf_splits: hfSplits } : {}),
        sample: parsedSample,
        seed: Number(seed) || 1,
        ratios,
        fields,
        ...(names.length ? { label_names: names } : {}),
        prompt,
      },
    }
  }

  const save = () =>
    run(async () => {
      const saved = await createDataset(card())
      onSaved(saved.id)
    })

  return (
    <div className="add-dataset">
      {error ? <div className="banner">{error}</div> : null}
      {!ratioOk ? <div className="banner">Ratios sum to {ratioSum.toFixed(2)}; they must sum to 1.</div> : null}
      <div className="step">
        <h3>1. Source</h3>
        <div className="form-row">
          <label className="field" title="hf:org/name, or file:/path/to/data.jsonl, .csv or .parquet (under ~/dgx-lab, the repo, or a folder in DGX_LAB_IMPORT_DIRS)">
            Source
            <input value={source} placeholder="hf:org/name" onChange={(event) => setSource(event.target.value)} />
          </label>
          {isHf ? (
            <label className="field">
              Config
              {configs.length ? (
                <select value={config} onChange={(event) => setConfig(event.target.value)}>
                  {configs.map((item) => <option key={item}>{item}</option>)}
                </select>
              ) : (
                <input value={config} placeholder="default" onChange={(event) => setConfig(event.target.value)} />
              )}
            </label>
          ) : null}
          <button type="button" className="btn solid" disabled={busy || source.length < 4} onClick={() => void inspect()}>
            Inspect
          </button>
        </div>
        {inspected && isHf && splitChoices.length ? (
          <div className="split-picks">
            <span className="muted">Pool splits</span>
            {splitChoices.map((item) => (
              <label key={item.split}>
                <input
                  type="checkbox"
                  checked={hfSplits.includes(item.split)}
                  onChange={(event) =>
                    setHfSplits(event.target.checked ? [...hfSplits, item.split] : hfSplits.filter((s) => s !== item.split))
                  }
                />
                {' '}{item.split}
              </label>
            ))}
          </div>
        ) : null}
      </div>

      {inspected ? (
        <>
          <div className="step">
            <h3>2. Map fields</h3>
            <div className="map-grid">
              <label className="field">
                Task
                <select value={task} onChange={(event) => pickTask(event.target.value as DatasetTask)}>
                  {DATASET_TASKS.map((item) => <option key={item}>{item}</option>)}
                </select>
              </label>
              {FIELD_KEYS[task].map((key) => (
                <label className="field" key={key}>
                  {key}
                  <select value={fields[key] ?? ''} onChange={(event) => setFields({ ...fields, [key]: event.target.value || null })}>
                    <option value="">Choose column</option>
                    {inspected.columns.map((column) => <option key={column}>{column}</option>)}
                  </select>
                </label>
              ))}
              {FIELD_KEYS[task].includes('label') ? (
                <label className="field" title="Comma separated; maps integer labels to names">
                  Label names
                  <input value={labelNames} onChange={(event) => setLabelNames(event.target.value)} placeholder="World, Sports, ..." />
                </label>
              ) : null}
            </div>
          </div>

          <div className="step">
            <h3>3. Prompt</h3>
            <label className="field" title="Placeholders: {labels} {text} {context} {question} {answer}">
              Template
              <textarea rows={4} value={prompt} onChange={(event) => setPrompt(event.target.value)} />
            </label>
            <span className="muted">{'Use {labels} {text} {context} {question} {answer}'}</span>
            <pre className="preview mono">{renderPreview(prompt, previewValues)}</pre>
          </div>

          <div className="step">
            <h3>4. Sample and split</h3>
            <div className="map-grid">
              <label className="field" title="Leave blank to keep every row">
                Rows
                <input type="number" min="3" value={sample} placeholder="All" onChange={(event) => setSample(event.target.value)} />
              </label>
              <label className="field">
                Seed
                <input type="number" value={seed} onChange={(event) => setSeed(event.target.value)} />
              </label>
              {RATIO_ORDER.map((key) => (
                <label className="field" key={key} title={key === 'gold' ? SPLIT_HINT : undefined}>
                  {key} ratio
                  <input
                    type="number"
                    step="0.05"
                    min="0"
                    max="1"
                    value={ratios[key]}
                    onChange={(event) => setRatios({ ...ratios, [key]: Number(event.target.value) })}
                  />
                </label>
              ))}
            </div>
          </div>

          <div className="step">
            <h3>5. Save</h3>
            <div className="map-grid">
              <label className="field">
                Id
                <input value={id} placeholder="my-dataset" onChange={(event) => setId(event.target.value)} />
              </label>
              <label className="field">
                Name
                <input value={name} onChange={(event) => setName(event.target.value)} />
              </label>
              <label className="field">
                License
                <input value={license} onChange={(event) => setLicense(event.target.value)} />
              </label>
            </div>
            <div className="form-row">
              <button type="button" className="btn solid" disabled={busy || !id.trim() || !mapped || !ratioOk} onClick={() => void save()}>
                Save and build
              </button>
            </div>
          </div>
        </>
      ) : null}
    </div>
  )
}
