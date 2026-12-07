import { useState } from 'react'
import type { TrainConfig, TrainOptions } from '../../api'
import { Term } from '../../components/Term'
import {
  ADV_GROUPS,
  GROUPS,
  advFields,
  targetsText,
  fieldValue,
  formatField,
  numberText,
  rangeOf,
  setField,
  visibleFields,
  type FieldDef,
  type FieldValue,
  type Range,
} from './fields'

function NumberInput({
  def,
  value,
  range,
  onChange,
}: {
  def: FieldDef
  value: number
  range: Range | null
  onChange: (value: number) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  const bad = range != null && (value < range.min || value > range.max)
  return (
    <>
      <input
        type="number"
        aria-label={def.label}
        aria-invalid={bad}
        min={range?.min}
        max={range?.max}
        step={def.step}
        value={draft ?? numberText(value)}
        onBlur={() => setDraft(null)}
        onChange={(event) => {
          setDraft(event.target.value)
          if (event.target.value !== '' && Number.isFinite(Number(event.target.value))) onChange(Number(event.target.value))
        }}
      />
      {def.slider && range ? (
        <input
          type="range"
          aria-label={`${def.label} slider`}
          min={range.min}
          max={range.max}
          step={def.step}
          value={Math.min(Math.max(value, range.min), range.max)}
          onChange={(event) => onChange(Number(event.target.value))}
        />
      ) : null}
      {range ? <span className={bad ? 'train-hint bad' : 'train-hint'}>{bad ? `Must be between ${range.min} and ${range.max}` : `${range.min} to ${range.max}`}</span> : null}
    </>
  )
}

export function Field({ def, config, limits, onChange }: { def: FieldDef; config: TrainConfig; limits: TrainOptions['limits']; onChange: (next: TrainConfig) => void }) {
  const value = fieldValue(config, def)
  const set = (next: FieldValue) => onChange(setField(config, def, next))
  return (
    <div className={def.kind === 'bool' ? 'train-field train-field-check' : 'train-field'}>
      <div className="train-field-label">
        <Term id={def.term}>{def.label}</Term>
      </div>
      {def.kind === 'number' && typeof value === 'number' ? (
        <NumberInput def={def} value={value} range={rangeOf(limits, def.key) ?? (def.range ? { min: def.range[0], max: def.range[1] } : null)} onChange={set} />
      ) : null}
      {def.kind === 'select' ? (
        <select aria-label={def.label} value={String(value ?? def.nullValue ?? '')} onChange={(event) => set(event.target.value === def.nullValue ? null : event.target.value)}>
          {def.options?.map((option) => (
            <option key={option.value} value={option.value}>{option.label}</option>
          ))}
        </select>
      ) : null}
      {def.kind === 'bool' ? (
        <label className="train-switch">
          <input type="checkbox" aria-label={def.label} checked={Boolean(value)} onChange={(event) => set(event.target.checked)} />
          <span>{value ? 'On' : 'Off'}</span>
        </label>
      ) : null}
      {def.kind === 'text' ? (
        <input
          type="text"
          aria-label={def.label}
          value={Array.isArray(value) ? value.join(', ') : String(value)}
          onChange={(event) => {
            const raw = event.target.value
            set(raw.includes(',') ? raw.split(',').map((part) => part.trim()).filter(Boolean) : raw)
          }}
        />
      ) : null}
    </div>
  )
}

/** Every training control, grouped. */
export function SettingsFields({ config, limits, onChange }: { config: TrainConfig; limits: TrainOptions['limits']; onChange: (next: TrainConfig) => void }) {
  return (
    <>
      {GROUPS.map((group) => {
        const fields = visibleFields(config, group)
        if (fields.length === 0) return null
        return (
          <fieldset key={group.id} className="train-group">
            <legend>{group.title}</legend>
            <div className="train-grid">
              {fields.map((def) => (
                <Field key={`${def.block}.${def.key}`} def={def} config={config} limits={limits} onChange={onChange} />
              ))}
            </div>
          </fieldset>
        )
      })}
    </>
  )
}

/** The frozen settings of a run, read-only, each label still explained. */
export function SettingsTable({ config }: { config: TrainConfig }) {
  return (
    <>
      {GROUPS.map((group) => {
        const fields = visibleFields(config, group)
        if (fields.length === 0) return null
        return (
          <section key={group.id} className="panel train-frozen">
            <h2>{group.title}</h2>
            <table className="train-kv">
              <tbody>
                {fields.map((def) => (
                  <tr key={`${def.block}.${def.key}`}>
                    <td><Term id={def.term}>{def.label}</Term></td>
                    <td className="mono">{formatField(def, fieldValue(config, def))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )
      })}
    </>
  )
}

const present = (config: TrainConfig, def: FieldDef) => (config[def.block] as Record<string, unknown> | undefined)?.[def.key] !== undefined

/** The round-2 settings of a run, read-only. Only settings the run actually carries are listed. */
export function AdvancedTable({ config }: { config: TrainConfig }) {
  return (
    <>
      {ADV_GROUPS.map((group) => {
        const fields = advFields(config, group).filter((def) => present(config, def))
        const showTargets = group.id === 'lora' && config.lora
        if (fields.length === 0 && !showTargets) return null
        return (
          <section key={group.id} className="panel train-frozen">
            <h2>{group.title}</h2>
            <table className="train-kv">
              <tbody>
                {showTargets ? <tr><td><Term id="targetModules">Target layers</Term></td><td className="mono">{targetsText(config.lora?.targets)}</td></tr> : null}
                {fields.map((def) => (
                  <tr key={`${def.block}.${def.key}`}>
                    <td><Term id={def.term}>{def.label}</Term></td>
                    <td className="mono">{formatField(def, fieldValue(config, def))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )
      })}
    </>
  )
}
