import type { DataReport, TrainConfig } from '../../api'
import { Term } from '../../components/Term'
import { formatCount } from '../../lib/format'
import { Bar } from './parts'
import { recipeLines } from './trainFormat'

const FIX_NAME: Record<string, string> = {
  drop_empty: 'Empty rows',
  min_chars: 'Short rows',
  tidy_whitespace: 'Whitespace',
  too_long: 'Rows over the maximum length',
  duplicates: 'Exact duplicates',
  near_duplicates: 'Near-duplicates',
  conflicts: 'Conflicting labels',
  overlap: 'Overlap with Test or Gold',
  balance: 'Class balance',
}

const SETTING_NAME: Record<string, string> = {
  one: 'one copy kept',
  cap: 'copies capped',
  drop: 'dropped',
  majority: 'most common label kept',
  drop_from_train: 'removed from training',
  oversample: 'small classes raised',
  true: 'on',
}

function Classes({ report }: { report: DataReport }) {
  const labels = [...new Set([...Object.keys(report.classes_before), ...Object.keys(report.classes_after)])]
    .sort((a, b) => (report.classes_before[b] ?? 0) - (report.classes_before[a] ?? 0))
    .slice(0, 12)
  if (labels.length === 0) return null
  const top = Math.max(1, ...labels.flatMap((label) => [report.classes_before[label] ?? 0, report.classes_after[label] ?? 0]))
  return (
    <div className="train-classes">
      <h3>Rows per label, before and after</h3>
      <ul>
        {labels.map((label) => (
          <li key={label}>
            <span className="train-label-name" title={label}>{label}</span>
            <span className="train-class-bars">
              <Bar value={report.classes_before[label] ?? 0} max={top} tone="info" label={`${label} before: ${report.classes_before[label] ?? 0} rows`} />
              <Bar value={report.classes_after[label] ?? 0} max={top} label={`${label} after: ${report.classes_after[label] ?? 0} rows`} />
            </span>
            <span className="mono">{formatCount(report.classes_before[label] ?? 0)} → {formatCount(report.classes_after[label] ?? 0)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** The recipe a run used and what it did to the rows. */
export function DataFixes({ config, report, datasetName }: { config: TrainConfig; report: DataReport | null | undefined; datasetName: (id: string) => string }) {
  const lines = recipeLines(config.data.recipe)
  const extras = config.data.extra_datasets ?? []
  return (
    <section className="panel train-frozen" aria-label="Data fixes">
      <h2><Term id="recipe">Data fixes</Term></h2>
      {lines.length === 0 ? <p className="muted">No fixes were applied: every row was kept.</p> : (
        <ul className="train-notes">
          {lines.map((line) => <li key={line}>{line}</li>)}
        </ul>
      )}
      {extras.length ? (
        <p className="muted">Mixed in: {extras.map((item) => `${datasetName(item.dataset_id)} (${item.limit == null ? 'all rows' : `${formatCount(item.limit)} rows`}, weight ${item.weight})`).join(', ')}</p>
      ) : null}
      {report ? (
        <>
          <table className="train-kv">
            <tbody>
              <tr><td>Rows in</td><td>{formatCount(report.rows_in.train)}{report.rows_in.extra ? ` and ${formatCount(report.rows_in.extra)} from added datasets` : ''}</td></tr>
              <tr><td>Training sample</td><td>{report.sampling?.mode === 'balanced' ? 'Balanced labels' : 'Source label proportions'} · {formatCount(report.sampling?.selected ?? report.rows_out.train)} selected{report.sampling?.requested != null ? ` of ${formatCount(report.sampling.requested)} requested` : ''}</td></tr>
              <tr><td>Rows out</td><td>{formatCount(report.rows_out.train)} to learn from, {formatCount(report.rows_out.val)} to check progress</td></tr>
            </tbody>
          </table>
          {report.steps.length ? (
            <div className="table-scroll">
              <table aria-label="What each fix did">
                <thead>
                  <tr><th>Fix</th><th>Removed</th><th>Added</th><th>Examples</th></tr>
                </thead>
                <tbody>
                  {report.steps.map((step) => (
                    <tr key={`${step.fix}-${String(step.setting)}`}>
                      <td>{FIX_NAME[step.fix] ?? step.fix.replaceAll('_', ' ')} <span className="muted">{SETTING_NAME[String(step.setting)] ?? String(step.setting).replaceAll('_', ' ')}</span></td>
                      <td>{formatCount(step.removed)}</td>
                      <td>{formatCount(step.added)}</td>
                      <td>
                        {step.examples.length ? (
                          <details className="train-examples">
                            <summary>Show examples ({Math.min(step.examples.length, 5)})</summary>
                            <ul>
                              {step.examples.slice(0, 5).map((row, index) => (
                                <li key={`${index}-${row.prompt}`}>
                                  <span className="train-example-text" title={row.prompt}>{row.prompt}</span>
                                  {row.label ? <span className="pill">{row.label}</span> : null}
                                </li>
                              ))}
                            </ul>
                          </details>
                        ) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          <Classes report={report} />
        </>
      ) : null}
    </section>
  )
}
