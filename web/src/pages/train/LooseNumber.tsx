import { useState } from 'react'
import type { Range } from './fields'

/** A number box that may be left blank (null) and keeps what you type until it parses. */
export function LooseNumber({
  label,
  value,
  range,
  step,
  blankText,
  onChange,
}: {
  label: string
  value: number | null
  range: Range | null
  step: number | 'any'
  blankText?: string
  onChange: (value: number | null) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  return (
    <input
      type="number"
      aria-label={label}
      min={range?.min}
      max={range?.max}
      step={step}
      placeholder={blankText}
      value={draft ?? (value == null ? '' : String(value))}
      onBlur={() => setDraft(null)}
      onChange={(event) => {
        setDraft(event.target.value)
        if (event.target.value === '' && blankText) onChange(null)
        else if (event.target.value !== '' && Number.isFinite(Number(event.target.value))) onChange(Number(event.target.value))
      }}
    />
  )
}
