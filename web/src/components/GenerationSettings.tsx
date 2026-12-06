import type { GenerationParams } from '../api'

type NumberKey = Exclude<keyof GenerationParams, 'thinking'>

type Props = {
  /** Overrides. A blank field is undefined and inherits. */
  value: GenerationParams
  systemPrompt: string
  onChange: (value: GenerationParams) => void
  onSystemPromptChange: (value: string) => void
  /** Batches cannot take a system prompt; hide the field there. */
  showSystemPrompt?: boolean
  /** The model's own defaults, shown as placeholders. */
  placeholders?: GenerationParams
  /** Thinking only applies to reasoning models. */
  showThinking?: boolean
  title?: string
  /** Show the base prompt field's label as this. */
  promptLabel?: string
  /** A one-line hint under the fields, e.g. about concurrency. */
  concurrencyNote?: string
}

export function GenerationSettingsForm({
  value,
  systemPrompt,
  onChange,
  onSystemPromptChange,
  showSystemPrompt = true,
  placeholders = {},
  showThinking = true,
  title = 'Generation',
  promptLabel = 'Base prompt',
  concurrencyNote,
}: Props) {
  function numberField(key: NumberKey, label: string, min?: number, max?: number, step = 'any') {
    const hint = placeholders[key]
    return (
      <label className="field" key={key}>
        {label}
        <input
          type="number"
          min={min}
          max={max}
          step={step}
          value={value[key] ?? ''}
          placeholder={hint === undefined ? 'inherit' : String(hint)}
          onChange={(event) => {
            const raw = event.target.value
            onChange({ ...value, [key]: raw === '' ? undefined : Number(raw) })
          }}
        />
      </label>
    )
  }

  const inheritedThinking = placeholders.thinking === undefined ? 'Model default' : `Model default (${placeholders.thinking ? 'on' : 'off'})`

  return (
    <section className="generation-settings" aria-label="Generation settings">
      <h2 title="Blank fields use the model's own settings">{title}</h2>
      <div className="form-row">
        {numberField('temperature', 'Temperature', 0, 2, '0.05')}
        {numberField('max_tokens', 'Max tokens', 1, undefined, '1')}
        {numberField('top_p', 'Top-p', 0, 1, '0.05')}
        {numberField('frequency_penalty', 'Frequency penalty', -2, 2, '0.1')}
        {numberField('presence_penalty', 'Presence penalty', -2, 2, '0.1')}
        {showThinking ? (
          <label className="field">
            <span title="Reasoning models only. Off is much faster for labels and short answers.">Thinking</span>
            <select
              value={value.thinking === undefined ? '' : String(value.thinking)}
              onChange={(event) => {
                const raw = event.target.value
                onChange({ ...value, thinking: raw === '' ? undefined : raw === 'true' })
              }}
            >
              <option value="">{inheritedThinking}</option>
              <option value="false">Off</option>
              <option value="true">On</option>
            </select>
          </label>
        ) : null}
        <div className="gen-concurrency">
          {numberField('concurrency', 'Concurrency', 1, 64, '1')}
          <button
            type="button"
            className="gen-chip"
            title="vLLM batches requests, so 8 is much faster than 1"
            onClick={() => onChange({ ...value, concurrency: 8 })}
          >
            Faster: 8
          </button>
        </div>
      </div>
      {concurrencyNote ? <p className="muted gen-note">{concurrencyNote}</p> : null}
      {showSystemPrompt ? (
        <label className="field prompt-field">
          {promptLabel}
          <textarea
            rows={3}
            value={systemPrompt}
            onChange={(event) => onSystemPromptChange(event.target.value)}
            placeholder="Optional instruction added before each dataset prompt"
          />
        </label>
      ) : null}
    </section>
  )
}
