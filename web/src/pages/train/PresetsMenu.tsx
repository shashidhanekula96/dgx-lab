import { useCallback, useEffect, useState } from 'react'
import { deletePreset, getPreset, listPresets, savePreset, type PresetSummary, type TrainConfig } from '../../api'
import { Drawer } from '../../components/Drawer'
import { Term } from '../../components/Term'
import { errorMessage } from '../../lib/terms'
import { applyPresetSettings } from './presetUtils'

/** Saved presets: load, save the current settings, delete. */
export function PresetsMenu({ config, onApply }: { config: TrainConfig; onApply: (next: TrainConfig) => void }) {
  const [open, setOpen] = useState(false)
  const [items, setItems] = useState<PresetSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)

  const load = useCallback(() => {
    listPresets()
      .then((rows) => {
        setItems(rows)
        setError(null)
      })
      .catch((err: unknown) => setError(errorMessage(err)))
  }, [])
  useEffect(() => {
    if (open) load()
  }, [open, load])

  async function use(id: string) {
    setError(null)
    try {
      const preset = await getPreset(id)
      onApply(applyPresetSettings(config, preset.settings))
      setNote(`Loaded ${preset.name}`)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function save() {
    setBusy(true)
    setError(null)
    try {
      const saved = await savePreset(name.trim(), description.trim(), config)
      setNote(`Saved ${saved.name}`)
      setName('')
      setDescription('')
      load()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  async function remove(id: string) {
    setError(null)
    try {
      await deletePreset(id)
      load()
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <>
      <button type="button" className="btn" onClick={() => { setNote(null); setOpen(true) }}>My presets</button>
      <Drawer title="My presets" open={open} onClose={() => setOpen(false)}>
        <div className="train-presets-menu">
          <p className="muted">A <Term id="preset">preset</Term> keeps your learning settings and data fixes so you can reuse them.</p>
          {error ? <div className="banner">{error}</div> : null}
          {note ? <p className="train-hint" role="status">{note}</p> : null}
          {items && items.length === 0 ? <p className="muted">Nothing saved yet.</p> : null}
          <ul className="train-preset-list">
            {(items ?? []).map((item) => (
              <li key={item.id}>
                <div>
                  <strong>{item.name}</strong>
                  {item.description ? <span className="muted">{item.description}</span> : null}
                </div>
                <div className="train-preset-actions">
                  <button type="button" className="btn" aria-label={`Load ${item.name}`} onClick={() => void use(item.id)}>Load</button>
                  <button type="button" className="btn danger" aria-label={`Delete ${item.name}`} onClick={() => void remove(item.id)}>Delete</button>
                </div>
              </li>
            ))}
          </ul>
          <fieldset className="train-group">
            <legend>Save the current settings</legend>
            <div className="train-field">
              <div className="train-field-label">Name</div>
              <input type="text" aria-label="Preset name" value={name} onChange={(event) => setName(event.target.value)} />
            </div>
            <div className="train-field">
              <div className="train-field-label">One line about it</div>
              <input type="text" aria-label="Preset description" value={description} onChange={(event) => setDescription(event.target.value)} />
            </div>
            <button type="button" className="btn solid" disabled={busy || !name.trim()} onClick={() => void save()}>Save preset</button>
          </fieldset>
        </div>
      </Drawer>
    </>
  )
}
