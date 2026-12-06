import { useEffect, useState } from 'react'
import { getPlaySettings, savePlaySettings, type LiveModel, type PlaySettingValues, type PlaySettings } from '../../api'
import { errorMessage } from '../../lib/terms'

type Draft = { thinking: '' | 'on' | 'off'; temperature: string; max_tokens: string; observation_format: string }

function toDraft(play: PlaySettingValues): Draft {
  return {
    thinking: play.thinking == null ? '' : play.thinking ? 'on' : 'off',
    temperature: play.temperature == null ? '' : String(play.temperature),
    max_tokens: play.max_tokens == null ? '' : String(play.max_tokens),
    observation_format: play.observation_format ?? 'structured',
  }
}

/** The model card's play block: how this model is decoded in the Arena. */
export function ModelSettings({ model, disabled }: { model: LiveModel | undefined; disabled: boolean }) {
  const scripted = !model || model.interface === 'control'
  const [settings, setSettings] = useState<PlaySettings | null>(null)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (!model || model.interface === 'control') return
    let cancelled = false
    getPlaySettings(model.id)
      .then((value) => {
        if (cancelled) return
        setSettings(value)
        setDraft(toDraft(value.play))
      })
      .catch((err: unknown) => {
        if (!cancelled) setMessage({ ok: false, text: errorMessage(err) })
      })
    return () => {
      cancelled = true
    }
  }, [model])

  const has = (field: keyof PlaySettingValues) => Boolean(settings?.fields.includes(field))
  const locked = disabled || scripted || saving || !draft

  async function onSave() {
    if (!model || !draft || !settings) return
    const body: PlaySettingValues = {}
    if (has('thinking')) body.thinking = draft.thinking === '' ? null : draft.thinking === 'on'
    if (has('temperature')) body.temperature = draft.temperature === '' ? null : Number(draft.temperature)
    if (has('max_tokens')) body.max_tokens = draft.max_tokens === '' ? null : Number(draft.max_tokens)
    if (has('observation_format')) body.observation_format = draft.observation_format as PlaySettingValues['observation_format']
    setSaving(true)
    setMessage(null)
    try {
      const saved = await savePlaySettings(model.id, body)
      setSettings(saved)
      setDraft(toDraft(saved.play))
      setMessage({ ok: true, text: `Saved: ${saved.settings_label}` })
    } catch (err) {
      setMessage({ ok: false, text: errorMessage(err) })
    } finally {
      setSaving(false)
    }
  }

  return (
    <details className="advanced arena-settings" data-testid="arena-settings">
      <summary>Model settings{settings ? <span className="muted"> · {settings.settings_label}</span> : null}</summary>
      {scripted ? (
        <p className="muted">Scripted players have no settings and ignore the rules.</p>
      ) : !draft ? (
        message ? <div className="banner">{message.text}</div> : <p className="muted">Loading…</p>
      ) : (
        <>
          <div className="arena-settings-grid">
            <label className="field" title="Ask a reasoning model to think before it answers">
              Thinking
              <select
                value={draft.thinking}
                disabled={locked || !has('thinking')}
                onChange={(event) => setDraft({ ...draft, thinking: event.target.value as Draft['thinking'] })}
              >
                <option value="">Model default</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </select>
            </label>
            <label className="field" title="0 always picks the most likely move; up to 2">
              Temperature
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={draft.temperature}
                placeholder={String(settings?.defaults.temperature ?? 0)}
                disabled={locked || !has('temperature')}
                onChange={(event) => setDraft({ ...draft, temperature: event.target.value })}
              />
            </label>
            <label className="field" title="Longest reply per move, 1 to 2048. Thinking needs room.">
              Max tokens
              <input
                type="number"
                min={1}
                max={2048}
                step={1}
                value={draft.max_tokens}
                placeholder={String(settings?.defaults.max_tokens ?? 16)}
                disabled={locked || !has('max_tokens')}
                onChange={(event) => setDraft({ ...draft, max_tokens: event.target.value })}
              />
            </label>
            <label className="field" title="Structured: coordinates and safe moves. Screen: the drawn map.">
              Board view
              <select
                value={draft.observation_format}
                disabled={locked || !has('observation_format')}
                onChange={(event) => setDraft({ ...draft, observation_format: event.target.value })}
              >
                {(settings?.observation_formats ?? ['structured', 'screen']).map((value) => (
                  <option key={value} value={value}>{value === 'screen' ? 'Screen' : 'Structured'}</option>
                ))}
              </select>
            </label>
          </div>
          {has('thinking') && draft.thinking === 'on' && Number(draft.max_tokens || settings?.defaults.max_tokens || 16) < 64 ? (
            <div className="banner warn" role="status">
              Thinking is on with a small token limit. Reasoning can use the budget before the model returns a move and adds latency. Turn it off for faster play or raise Max tokens.
            </div>
          ) : null}
          <div className="page-actions">
            <button className="btn" type="button" data-testid="arena-settings-save" disabled={locked} onClick={onSave}>
              {saving ? 'Saving' : 'Save settings'}
            </button>
            {message ? <span className={message.ok ? 'muted' : 'arena-error-text'} role="status">{message.text}</span> : null}
          </div>
        </>
      )}
    </details>
  )
}
