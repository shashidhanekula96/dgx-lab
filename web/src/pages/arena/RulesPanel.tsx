import { useEffect, useState } from 'react'
import { getArenaRules, resetArenaRules, saveArenaRules, type ArenaRules, type LiveModel } from '../../api'
import { errorMessage } from '../../lib/terms'

const LIMIT = 4000

export function RulesPanel({
  model,
  standing,
  screen,
  busy,
  onChanged,
}: {
  model: LiveModel | undefined
  standing: string
  screen: string
  busy: boolean
  onChanged: () => void
}) {
  const [rules, setRules] = useState<ArenaRules | null>(null)
  const [draft, setDraft] = useState('')
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)
  const modelId = model?.id ?? ''

  useEffect(() => {
    let cancelled = false
    getArenaRules(modelId)
      .then((value) => {
        if (cancelled) return
        setRules(value)
        setDraft(value.rules)
      })
      .catch((err: unknown) => {
        if (!cancelled) setMessage({ ok: false, text: errorMessage(err) })
      })
    return () => {
      cancelled = true
    }
  }, [modelId])

  const limit = rules?.max_chars ?? LIMIT
  const length = draft.trim().length
  const changed = rules != null && draft.trim() !== rules.rules
  const invalid = length === 0 || length > limit

  async function apply(action: () => Promise<ArenaRules>, done: string) {
    setSaving(true)
    setMessage(null)
    try {
      await action()
      const fresh = await getArenaRules(modelId)
      setRules(fresh)
      setDraft(fresh.rules)
      setMessage({ ok: true, text: done })
      onChanged()
    } catch (err) {
      setMessage({ ok: false, text: errorMessage(err) })
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="arena-panel-body">
      <div className="arena-rules-head">
        <span className="muted">Rules every model gets</span>
        {rules ? (
          <span className="arena-rules-meta">
            <span className={`pill${rules.edited ? ' warn' : ''}`} data-testid="arena-rules-state">{rules.edited ? 'edited' : 'default'}</span>
            <span className="mono muted" title="Rules version, logged with every match">{rules.sha.slice(0, 8)}</span>
          </span>
        ) : null}
      </div>
      {model?.interface === 'control' ? (
        <p className="muted">Scripted players ignore the rules. Pick a model to see what it gets.</p>
      ) : null}
      <textarea
          aria-label="Rules text"
          data-testid="arena-rules-text"
          className="arena-rules-text"
          value={draft}
          rows={10}
          disabled={!rules || saving}
          onChange={(event) => {
            setDraft(event.target.value)
            setMessage(null)
          }}
        />
      <div className="arena-rules-actions">
        <button
          className="btn solid"
          type="button"
          data-testid="arena-rules-save"
          disabled={!changed || invalid || saving || busy}
          onClick={() => apply(() => saveArenaRules(draft), 'Saved. The next match uses these rules.')}
        >
          Save
        </button>
        <button
          className="btn"
          type="button"
          data-testid="arena-rules-reset"
          disabled={!rules?.edited || saving || busy}
          onClick={() => apply(resetArenaRules, 'Default rules restored.')}
        >
          Reset to default
        </button>
        {changed ? (
          <button className="btn" type="button" disabled={saving} onClick={() => setDraft(rules?.rules ?? '')}>
            Undo
          </button>
        ) : null}
        <span className={`arena-counter${length > limit ? ' over' : ''}`}>{length}/{limit}</span>
      </div>
      {message ? (
        <p className={message.ok ? 'arena-ok-text' : 'arena-error-text'} role="status" data-testid="arena-rules-message">{message.text}</p>
      ) : null}
      <details className="arena-thought">
        <summary>Full instructions sent</summary>
        <pre className="model-saw" data-testid="model-rules">{standing || '—'}</pre>
      </details>
      <h3 className="arena-sub">What the model saw this move</h3>
      <pre className="model-saw" data-testid="model-saw">{screen || '—'}</pre>
    </div>
  )
}
