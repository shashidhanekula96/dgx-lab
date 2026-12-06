import { useState } from 'react'
import type { TrainConfig, TrainOptions } from '../../api'
import { Term } from '../../components/Term'
import { ADV_GROUPS, advFields } from './fields'
import { Field } from './SettingsFields'

const PRESET_TARGETS = ['attention', 'mlp', 'all-linear'] as const
const TARGET_LABEL: Record<(typeof PRESET_TARGETS)[number], string> = { attention: 'Attention', mlp: 'MLP', 'all-linear': 'All linear layers' }

/** Which layers get the LoRA add-on: a preset or a typed list. */
function TargetsField({ config, onChange }: { config: TrainConfig; onChange: (next: TrainConfig) => void }) {
  const lora = config.lora
  const [custom, setCustom] = useState(false)
  if (!lora) return null
  const value = lora.targets
  const preset = typeof value === 'string' && (PRESET_TARGETS as readonly string[]).includes(value) ? value : null
  const isCustom = custom || preset == null
  const set = (targets: string | string[]) => onChange({ ...config, lora: { ...lora, targets } })
  return (
    <div className="train-field">
      <div className="train-field-label"><Term id="targetModules">Target layers</Term></div>
      <select
        aria-label="Target layers"
        value={isCustom ? 'custom' : String(preset)}
        onChange={(event) => {
          if (event.target.value === 'custom') {
            setCustom(true)
            set(Array.isArray(value) ? value : [])
          } else {
            setCustom(false)
            set(event.target.value)
          }
        }}
      >
        {PRESET_TARGETS.map((item) => (
          <option key={item} value={item}>{TARGET_LABEL[item]}</option>
        ))}
        <option value="custom">My own list</option>
      </select>
      {isCustom ? (
        <input
          type="text"
          aria-label="Layer names"
          placeholder="q_proj, v_proj"
          value={Array.isArray(value) ? value.join(', ') : ''}
          onChange={(event) => set(event.target.value.split(',').map((part) => part.trim()).filter(Boolean))}
        />
      ) : null}
    </div>
  )
}

/** Choose the model to start from, tuned ones included. Switching rebuilds the settings for that model. */
function StartFrom({ config, options, onPick }: { config: TrainConfig; options: TrainOptions; onPick: (id: string) => void }) {
  const usable = options.models.filter((item) => item.installed && !item.blocker)
  const current = options.models.find((item) => item.id === config.base_model)
  return (
    <div className="train-field">
      <div className="train-field-label"><Term id="tunedStart">Start from</Term></div>
      <select aria-label="Start from" value={config.base_model} onChange={(event) => onPick(event.target.value)}>
        {usable.map((item) => (
          <option key={item.id} value={item.id}>{item.name}{item.trained_from ? ` (tuned from ${item.trained_from.base_model})` : ''}</option>
        ))}
      </select>
      <span className="train-hint">
        {current?.trained_from ? 'A model you trained earlier: this run continues from it. ' : ''}
        Changing it resets the settings below to that model&apos;s defaults.
      </span>
    </div>
  )
}

/** Round-2 controls in accordions. Controls that do not apply to the model are not drawn at all. */
export function AdvancedSettings({
  config,
  options,
  onChange,
  onPickModel,
}: {
  config: TrainConfig
  options: TrainOptions
  onChange: (next: TrainConfig) => void
  onPickModel: (id: string) => void
}) {
  return (
    <div className="train-advanced" aria-label="More settings">
      <details className="train-acc">
        <summary>Start from</summary>
        <div className="train-grid">
          <StartFrom config={config} options={options} onPick={onPickModel} />
        </div>
      </details>
      {ADV_GROUPS.map((group) => {
        const fields = advFields(config, group)
        if (fields.length === 0) return null
        return (
          <details key={group.id} className="train-acc">
            <summary>{group.title}</summary>
            <div className="train-grid">
              {group.id === 'lora' ? <TargetsField config={config} onChange={onChange} /> : null}
              {fields.map((def) => (
                <Field key={`${def.block}.${def.key}`} def={def} config={config} limits={options.limits} onChange={onChange} />
              ))}
            </div>
          </details>
        )
      })}
    </div>
  )
}
