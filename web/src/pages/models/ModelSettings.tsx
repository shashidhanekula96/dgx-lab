import { useState } from 'react'
import { definedOnly, settingsLabel, updateModelSettings, type GenerationParams, type ModelCardDetail, type PromptTemplate } from '../../api'
import { GenerationSettingsForm } from '../../components/GenerationSettings'
import { errorMessage } from '../../lib/terms'

const BASE_PROMPT_LIMIT = 8000

/** Per-model base prompt, default template and generation settings. Blank fields inherit. */
export function ModelSettings({ model, templates, onSaved }: {
  model: ModelCardDetail
  templates: PromptTemplate[]
  onSaved: () => void
}) {
  const saved = model.defaults
  const [systemPrompt, setSystemPrompt] = useState(saved?.system_prompt ?? '')
  const [promptId, setPromptId] = useState(saved?.prompt_id ?? '')
  const [generation, setGeneration] = useState<GenerationParams>(saved?.generation ?? {})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const label = settingsLabel(generation, { reasoning: model.reasoning, systemPrompt, promptId })

  async function save(body: Parameters<typeof updateModelSettings>[1]) {
    setBusy(true)
    setError(null)
    try {
      await updateModelSettings(model.id, body)
      onSaved()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const submit = () =>
    save({
      ...(promptId ? { prompt_id: promptId } : { system_prompt: systemPrompt }),
      generation: definedOnly(generation),
    })

  return (
    <div className="model-settings">
      {error ? <div className="banner">{error}</div> : null}
      <label className="field">
        Base prompt
        <textarea
          rows={5}
          maxLength={BASE_PROMPT_LIMIT}
          value={systemPrompt}
          disabled={Boolean(promptId)}
          placeholder="Sent as the system message on every request"
          onChange={(event) => setSystemPrompt(event.target.value)}
        />
        <span className="muted model-settings-count">{systemPrompt.length} / {BASE_PROMPT_LIMIT}</span>
      </label>
      <label className="field">
        <span title="A model uses either a base prompt or a template. Choosing a template replaces the base prompt.">Default prompt template</span>
        <select value={promptId} onChange={(event) => setPromptId(event.target.value)}>
          <option value="">None</option>
          {templates.map((item) => <option key={item.id} value={item.id}>{item.id} ({item.task})</option>)}
        </select>
      </label>
      <GenerationSettingsForm
        value={generation}
        systemPrompt=""
        onChange={setGeneration}
        onSystemPromptChange={() => undefined}
        showSystemPrompt={false}
        showThinking={model.reasoning}
        concurrencyNote="8 is much faster; vLLM batches requests."
      />
      <p className="model-settings-effect" aria-live="polite">
        <span className="muted">Settings in effect</span> {label || 'server defaults'}
      </p>
      <div className="model-settings-actions">
        <button className="btn solid" type="button" disabled={busy} onClick={() => void submit()}>Save</button>
        <button className="btn" type="button" disabled={busy} onClick={() => void save({})}>Reset to defaults</button>
      </div>
    </div>
  )
}
