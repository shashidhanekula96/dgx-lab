import type { Preflight } from '../../api'
import { Term } from '../../components/Term'
import { formatCount } from '../../lib/format'
import { Bar } from './parts'

/** What the data looks like, in plain language. */
export function DataChecks({ preflight, maxLen }: { preflight: Preflight | null; maxLen: number }) {
  if (!preflight) return <p className="muted">Checking the data…</p>
  const { data } = preflight
  const labels = Object.entries(data.labels).sort((a, b) => b[1] - a[1])
  const top = labels[0]?.[1] ?? 0
  const rarest = labels.length ? labels[labels.length - 1] : null
  const ratio = rarest && rarest[1] > 0 ? top / rarest[1] : null
  const leaked = data.leak.test + data.leak.gold
  return (
    <div className="train-checks">
      <section className="panel train-fact">
        <h3>Rows</h3>
        <p>
          <strong>{formatCount(data.train_rows)}</strong> rows to learn from and <strong>{formatCount(data.val_rows)}</strong> held back to check progress.
        </p>
      </section>
      {leaked > 0 ? (
        <section className="train-leak" role="alert">
          <h3><Term id="leakage">Data leakage</Term></h3>
          <p>
            {data.leak.test > 0 ? `${formatCount(data.leak.test)} training prompts also appear in the Test split. ` : ''}
            {data.leak.gold > 0 ? `${formatCount(data.leak.gold)} also appear in Gold. ` : ''}
            Scores on those splits will look better than they are; remove them with the fix above or judge on a split without overlap.
          </p>
        </section>
      ) : (
        <section className="panel train-fact">
          <h3><Term id="leakage">Data leakage</Term></h3>
          <p>No training prompt appears in Test or Gold, after the fixes you chose.</p>
        </section>
      )}
      <section className="panel train-fact">
        <h3>Row length</h3>
        <p>
          Typical row is <strong>{formatCount(data.length.p50)}</strong> characters (about {formatCount(Math.round(data.length.p50 / 4))} tokens), 95% are under <strong>{formatCount(data.length.p95)}</strong>, the longest is {formatCount(data.length.max)}.
          {data.length.p95 / 4 > maxLen ? ` Max length is ${formatCount(maxLen)}, so the longest rows will be cut.` : ''}
        </p>
      </section>
      <section className="panel train-fact train-labels">
        <h3><Term id="imbalance">Label balance</Term></h3>
        {labels.length === 0 ? (
          <p className="muted">This dataset has no fixed set of labels.</p>
        ) : (
          <>
            {ratio != null && ratio >= 3 ? (
              <p>The most common label has {ratio >= 10 ? 'over 10' : ratio.toFixed(0)} times as many rows as the rarest.</p>
            ) : (
              <p>Labels are reasonably even.</p>
            )}
            <ul>
              {labels.slice(0, 12).map(([label, count]) => (
                <li key={label}>
                  <span className="train-label-name" title={label}>{label}</span>
                  <Bar value={count} max={top} label={`${label}: ${count} rows`} />
                  <span className="mono">{formatCount(count)}</span>
                </li>
              ))}
            </ul>
            {labels.length > 12 ? <p className="muted">and {labels.length - 12} more labels</p> : null}
          </>
        )}
      </section>
    </div>
  )
}
