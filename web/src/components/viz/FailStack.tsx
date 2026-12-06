import type { FailStackItem } from '../../api'

const TONES: Record<string, string> = {
  empty_pred: 'fail',
  missing_gold: 'warn',
  format_fail: 'warn',
  wrong_label: 'fail',
  extract_miss: 'fail',
  prob_miss: 'fail',
  low_f1: 'info',
}

export function FailStack({ items, total }: { items: FailStackItem[]; total: number }) {
  if (!items.length) {
    return <p className="muted">No fail reasons. Every scored case passed the task rule.</p>
  }
  const denom = Math.max(total, items.reduce((sum, item) => sum + item.n, 0), 1)
  return (
    <div className="fail-stack">
      <div className="fail-bar">
        {items.map((item) => (
          <div
            key={item.name}
            className={`fail-seg ${TONES[item.name] ?? 'info'}`}
            style={{ width: `${(item.n / denom) * 100}%` }}
            title={`${item.name.replaceAll('_', ' ')}: ${item.n}`}
          />
        ))}
      </div>
      <ul className="fail-legend">
        {items.map((item) => (
          <li key={item.name}>
            <span className={`pill ${TONES[item.name] ?? 'info'}`}>{item.name.replaceAll('_', ' ')}</span>
            <span className="mono">{item.n}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
