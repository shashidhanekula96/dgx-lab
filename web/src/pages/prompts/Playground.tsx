import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  definedOnly,
  mergeGeneration,
  runPlayground,
  settingsLabel,
  updateModelSettings,
  type DatasetCard,
  type GenerationParams,
  type ModelCardDetail,
  type PlaygroundResult,
  type PromptTemplate,
} from '../../api'
import { GenerationSettingsForm } from '../../components/GenerationSettings'
import { formatMs } from '../../lib/format'
import { SPLITS, errorMessage } from '../../lib/terms'
import { Messages } from './Messages'

type Form = {
  source: 'dataset' | 'text'
  datasetId: string
  split: string
  index: number
  text: string
  systemPrompt: string
  promptId: string
  generation: GenerationParams
}

type Trial = { id: number; form: Form; result: PlaygroundResult; label: string }

const HISTORY = 8

const sameGeneration = (a: GenerationParams, b: GenerationParams) => JSON.stringify(Object.entries(definedOnly(a)).sort()) === JSON.stringify(Object.entries(definedOnly(b)).sort())

/** Try one row or free text on a ready model, with any settings. Nothing is written. */
export function Playground({ model, choices = [], onPick, datasets, templates, onSaved }: {
  /** The model to try, or undefined when none is ready. */
  model: ModelCardDetail | undefined
  /** Every ready chat model; a picker appears when there is more than one. */
  choices?: ModelCardDetail[]
  onPick?: (id: string) => void
  datasets: DatasetCard[]
  templates: PromptTemplate[]
  onSaved: () => void
}) {
  const ready = datasets.filter((item) => item.ready)
  const [form, setForm] = useState<Form>({
    source: 'text',
    datasetId: '',
    split: 'gold',
    index: 0,
    text: '',
    systemPrompt: '',
    promptId: '',
    generation: {},
  })
  const [result, setResult] = useState<PlaygroundResult | null>(null)
  const [history, setHistory] = useState<Trial[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const patch = (change: Partial<Form>) => setForm((current) => ({ ...current, ...change }))
  const dataset = ready.find((item) => item.id === form.datasetId) ?? ready[0]
  const rowCount = dataset ? dataset.splits?.[form.split as 'gold'] ?? dataset.rows : 0
  const lastRow = Math.max(0, rowCount - 1)
  const offered = form.source === 'dataset' && dataset ? templates.filter((item) => item.task === dataset.task) : templates
  const defaults = model?.defaults
  const dataMode = form.source === 'dataset'
  const canRun = Boolean(model) && !busy && (dataMode ? Boolean(dataset) : form.text.trim().length > 0)

  const merged = mergeGeneration(defaults?.generation, form.generation)
  const promptDiffers = form.promptId
    ? form.promptId !== (defaults?.prompt_id ?? '')
    : form.systemPrompt.trim() !== '' && form.systemPrompt.trim() !== (defaults?.system_prompt ?? '').trim()
  const differs = Boolean(defaults) && (!sameGeneration(merged, defaults?.generation ?? {}) || promptDiffers)

  async function run() {
    if (!model) return
    setBusy(true)
    setError(null)
    setNotice(null)
    const generation = definedOnly(form.generation)
    try {
      const next = await runPlayground({
        model_id: model.id,
        ...(dataMode && dataset ? { dataset_id: dataset.id, split: form.split, index: form.index } : { user: form.text }),
        ...(form.systemPrompt.trim() ? { system_prompt: form.systemPrompt } : {}),
        ...(form.promptId ? { prompt_id: form.promptId } : {}),
        ...(Object.keys(generation).length ? { generation } : {}),
      })
      const label = settingsLabel(next.effective.generation, {
        reasoning: model.reasoning,
        systemPrompt: next.effective.system_prompt,
        promptId: next.effective.prompt_id,
      }) || 'server defaults'
      setResult(next)
      setHistory((current) => [{ id: Date.now(), form, result: next, label }, ...current].slice(0, HISTORY))
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  async function saveDefaults() {
    if (!model || !defaults) return
    setError(null)
    setNotice(null)
    const promptPart = form.promptId
      ? { prompt_id: form.promptId }
      : form.systemPrompt.trim()
        ? { system_prompt: form.systemPrompt }
        : { system_prompt: defaults.system_prompt, ...(defaults.prompt_id ? { prompt_id: defaults.prompt_id } : {}) }
    try {
      await updateModelSettings(model.id, { ...promptPart, generation: merged })
      patch({ generation: {}, systemPrompt: '', promptId: '' })
      setNotice(`Saved as ${model.name} defaults.`)
      onSaved()
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  const runQuery = new URLSearchParams()
  if (model) runQuery.set('model', model.id)
  if (dataMode && dataset) {
    runQuery.set('dataset', dataset.id)
    runQuery.set('split', form.split)
  }
  if (merged.thinking !== undefined) runQuery.set('thinking', merged.thinking ? '1' : '0')
  if (merged.concurrency !== undefined) runQuery.set('concurrency', String(merged.concurrency))
  if (form.promptId) runQuery.set('prompt', form.promptId)

  return (
    <section className="prompts-section" aria-label="Playground">
      <div className="prompts-section-head">
        <h2>Playground</h2>
        {model && choices.length > 1 && onPick ? (
          <select aria-label="Model to try" value={model.id} onChange={(event) => onPick(event.target.value)}>
            {choices.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
          </select>
        ) : model ? <span className="pill ok">{model.name}</span> : null}
      </div>
      {!model ? (
        <div className="banner warn">
          No model is ready. Serve one, pull one into Ollama, or connect an endpoint on <Link to="/models">Models</Link>.
        </div>
      ) : null}
      {error ? <div className="banner">{error}</div> : null}
      {notice ? <div className="banner ok">{notice}</div> : null}
      <div className="panel playground-form">
        <div className="form-row">
          <label className="field">
            Input
            <select value={form.source} onChange={(event) => patch({ source: event.target.value as Form['source'] })}>
              <option value="text">Free text</option>
              <option value="dataset">Dataset row</option>
            </select>
          </label>
          {dataMode ? (
            <>
              <label className="field">
                Dataset
                <select value={dataset?.id ?? ''} onChange={(event) => patch({ datasetId: event.target.value, index: 0, promptId: '' })}>
                  {ready.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
                </select>
              </label>
              <label className="field">
                Split
                <select value={form.split} onChange={(event) => patch({ split: event.target.value, index: 0 })}>
                  {SPLITS.map((item) => <option key={item} value={item}>{item}</option>)}
                </select>
              </label>
              <div className="playground-row-nav">
                <button className="btn" type="button" disabled={form.index <= 0} onClick={() => patch({ index: form.index - 1 })}>Prev</button>
                <label className="field">
                  Row
                  <input
                    type="number"
                    min={0}
                    max={lastRow}
                    value={form.index}
                    onChange={(event) => patch({ index: Math.min(lastRow, Math.max(0, Number(event.target.value) || 0)) })}
                  />
                </label>
                <button className="btn" type="button" disabled={form.index >= lastRow} onClick={() => patch({ index: form.index + 1 })}>Next</button>
                <button className="btn" type="button" onClick={() => patch({ index: Math.floor(Math.random() * (lastRow + 1)) })}>Random</button>
              </div>
            </>
          ) : null}
        </div>
        {!dataMode ? (
          <label className="field">
            Text
            <textarea rows={4} value={form.text} placeholder="Sent as the user message" onChange={(event) => patch({ text: event.target.value })} />
          </label>
        ) : null}
        <label className="field">
          <span title="A model uses either a base prompt or a template. A template replaces the base prompt.">Prompt template</span>
          <select value={form.promptId} onChange={(event) => patch({ promptId: event.target.value })}>
            <option value="">{defaults?.prompt_id ? `Model default (${defaults.prompt_id})` : 'None'}</option>
            {offered.map((item) => <option key={item.id} value={item.id}>{item.id}</option>)}
          </select>
        </label>
        <GenerationSettingsForm
          value={form.generation}
          systemPrompt={form.systemPrompt}
          onChange={(generation) => patch({ generation })}
          onSystemPromptChange={(systemPrompt) => patch({ systemPrompt })}
          placeholders={defaults?.generation}
          showThinking={model?.reasoning ?? true}
          title="Settings"
        />
        <div className="playground-actions">
          <button className="btn solid" type="button" disabled={!canRun} onClick={() => void run()}>{busy ? 'Running…' : 'Run'}</button>
          {model && differs ? (
            <button className="btn" type="button" onClick={() => void saveDefaults()}>Save these settings as {model.name} defaults</button>
          ) : null}
          {model ? <Link className="btn" to={`/run?${runQuery.toString()}`}>Use in a run</Link> : null}
        </div>
      </div>
      {result ? <ResultCard result={result} reasoning={model?.reasoning} /> : null}
      {history.length ? (
        <div className="playground-history">
          <h3>Recent trials</h3>
          <table className="playground-table">
            <thead>
              <tr><th>Settings</th><th>Prediction</th><th>Result</th><th>Latency</th></tr>
            </thead>
            <tbody>
              {history.map((trial) => (
                <tr
                  key={trial.id}
                  className={trial.result === result ? 'selected' : ''}
                  title="Click to restore these settings"
                  onClick={() => {
                    setForm(trial.form)
                    setResult(trial.result)
                  }}
                >
                  <td>{trial.label}</td>
                  <td className="playground-pred">{trial.result.prediction || '—'}</td>
                  <td>{trial.result.scored ? (trial.result.scored.ok ? 'Pass' : 'Miss') : '—'}</td>
                  <td>{formatMs(trial.result.latency_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  )
}

function ResultCard({ result, reasoning }: { result: PlaygroundResult; reasoning?: boolean }) {
  const effective = settingsLabel(result.effective.generation, {
    reasoning,
    systemPrompt: result.effective.system_prompt,
    promptId: result.effective.prompt_id,
  })
  return (
    <div className="panel playground-result">
      <div className="playground-result-head">
        {result.scored ? <span className={`pill ${result.scored.ok ? 'ok' : 'fail'}`}>{result.scored.ok ? 'Pass' : 'Miss'}</span> : null}
        <span className="muted">{formatMs(result.latency_ms)}</span>
        <span className="muted">{result.prompt_tokens} prompt tokens</span>
        <span className="muted">{result.completion_tokens} output tokens</span>
        {result.tokens_per_second != null ? <span className="muted">{result.tokens_per_second.toFixed(1)} tokens/s</span> : null}
      </div>
      <dl className="playground-facts">
        <dt>Prediction</dt>
        <dd><b>{result.prediction || '—'}</b></dd>
        {result.reference != null ? (
          <>
            <dt>Expected</dt>
            <dd>{result.reference}</dd>
          </>
        ) : null}
        <dt>Settings used</dt>
        <dd>{effective || 'server defaults'}</dd>
      </dl>
      <h3>Messages sent</h3>
      <Messages messages={result.messages} />
      <h3>Raw output</h3>
      <pre className="playground-raw">{result.raw || '—'}</pre>
    </div>
  )
}
