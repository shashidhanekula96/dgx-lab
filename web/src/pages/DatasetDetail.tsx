import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { datasetDownloadUrl, getDatasetPreview, type DatasetCard, type DatasetReport, type PreviewRow } from '../api'
import { StatusDot } from '../components/StatusDot'
import { clip, formatCount, huggingfaceUrl } from '../lib/format'
import { SPLITS, SPLIT_HINT } from '../lib/terms'
import { checkLabel, checkTone } from './datasetChecks'

const MAX_LABEL_PILLS = 8

/** Everything about one dataset: source, checks, labels, a gold preview and downloads. */
export function DatasetDetail({ dataset, report }: { dataset: DatasetCard; report: DatasetReport | null }) {
  const [preview, setPreview] = useState<PreviewRow[]>([])
  useEffect(() => {
    if (!dataset.ready) return
    getDatasetPreview(dataset.id, 'gold', 5)
      .then((res) => setPreview(res.rows))
      .catch(() => setPreview([]))
  }, [dataset.id, dataset.ready])

  const cardUrl = huggingfaceUrl(dataset.source)
  const labels = Object.entries(report?.labels.gold ?? {}).sort((a, b) => b[1] - a[1])
  const hashes = Object.entries(report?.card.sha256 ?? {})
  const license = report?.card.license ?? dataset.license
  const downloads = SPLITS.filter((split) => (dataset.splits?.[split] ?? 0) > 0)

  return (
    <>
      <p className="muted">{dataset.description}</p>
      <dl className="detail-facts">
        <dt>Source</dt>
        <dd>{cardUrl ? <a href={cardUrl} target="_blank" rel="noreferrer">{dataset.source}</a> : dataset.source ?? '—'}</dd>
        <dt>License</dt>
        <dd>{license || '—'}</dd>
      </dl>
      <div className="form-row">
        <Link className="btn solid" to={`/run?dataset=${encodeURIComponent(dataset.id)}`}>Run on this dataset</Link>
        {downloads.map((split) => (
          <a key={split} className="btn" href={datasetDownloadUrl(dataset.id, split)} title={split === 'gold' ? SPLIT_HINT : undefined}>
            Download {split}
          </a>
        ))}
      </div>
      {report ? (
        <section>
          <h3>Checks</h3>
          <ul className="check-list">
            {report.checks.map((check) => (
              <li key={check.name}>
                <StatusDot tone={checkTone(check)} label={checkLabel(check.name)} />
                <span className="muted"> {check.detail}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {labels.length > 0 && labels.length <= MAX_LABEL_PILLS ? (
        <section>
          <h3>Labels</h3>
          <div className="pill-row">
            {labels.map(([label, count]) => <span key={label} className="pill info">{label} {formatCount(count)}</span>)}
          </div>
        </section>
      ) : null}
      {preview.length > 0 ? (
        <section>
          <h3 title={SPLIT_HINT}>Gold preview</h3>
          <ul className="preview-list">
            {preview.map((row) => (
              <li key={row.id}>
                <div>{clip(row.prompt, 160)}</div>
                <div className="muted">{clip(row.reference, 80)}</div>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {hashes.length > 0 ? (
        <details className="advanced">
          <summary>File hashes</summary>
          {hashes.map(([split, sha]) => (
            <div key={split} className="muted hash-line">sha256 {split} {sha ?? '—'}</div>
          ))}
        </details>
      ) : null}
    </>
  )
}
