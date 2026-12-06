import type { Tone } from '../lib/tone'

/** A small coloured dot with a text label; the label carries the meaning, the colour only reinforces it. */
export function StatusDot({ tone, label, title }: { tone: Tone; label: string; title?: string }) {
  return (
    <span className={`status-dot ${tone}`} title={title}>
      <i aria-hidden="true" />
      {label}
    </span>
  )
}
