import type { ExtraDataset, TrainConfig, TrainOptions } from '../../api'
import { formatCount } from '../../lib/format'
import { LooseNumber } from './LooseNumber'

const MAX_EXTRA = 5

/** Mix rows of other datasets with the same task into the training rows. */
export function ExtraDatasets({ config, options, onChange }: { config: TrainConfig; options: TrainOptions; onChange: (next: TrainConfig) => void }) {
  const task = options.datasets.find((item) => item.id === config.dataset_id)?.task
  const extras = config.data.extra_datasets ?? []
  const nameOf = (id: string) => options.datasets.find((item) => item.id === id)?.name ?? id
  const candidates = options.datasets.filter((item) => item.task === task && item.id !== config.dataset_id && !extras.some((extra) => extra.dataset_id === item.id))
  const set = (next: ExtraDataset[]) => onChange({ ...config, data: { ...config.data, extra_datasets: next.length ? next : undefined } })
  const edit = (id: string, patch: Partial<ExtraDataset>) => set(extras.map((extra) => (extra.dataset_id === id ? { ...extra, ...patch } : extra)))
  if (candidates.length === 0 && extras.length === 0) return null
  return (
    <section className="panel train-card train-extra" aria-label="Add more data">
      <h2>Add more data</h2>
      <p className="muted">Other datasets with the same task can be mixed into the training rows.</p>
      {extras.length ? (
        <ul className="train-extra-list">
          {extras.map((extra) => (
            <li key={extra.dataset_id}>
              <strong>{nameOf(extra.dataset_id)}</strong>
              <div className="train-field">
                <div className="train-field-label">Rows to take</div>
                <LooseNumber label={`Rows to take from ${nameOf(extra.dataset_id)}`} value={extra.limit} range={{ min: 1, max: 10000000 }} step={100} blankText="All rows" onChange={(value) => edit(extra.dataset_id, { limit: value })} />
              </div>
              <div className="train-field">
                <div className="train-field-label">Weight</div>
                <LooseNumber label={`Weight of ${nameOf(extra.dataset_id)}`} value={extra.weight} range={{ min: 0.1, max: 10 }} step={0.1} onChange={(value) => value != null && edit(extra.dataset_id, { weight: value })} />
              </div>
              <button type="button" className="btn" onClick={() => set(extras.filter((item) => item.dataset_id !== extra.dataset_id))}>Remove</button>
            </li>
          ))}
        </ul>
      ) : null}
      {extras.length < MAX_EXTRA && candidates.length ? (
        <div className="train-extra-add">
          {candidates.map((item) => (
            <button key={item.id} type="button" className="btn" onClick={() => set([...extras, { dataset_id: item.id, limit: null, weight: 1 }])}>
              Add {item.name} <span className="muted">{formatCount(item.train_rows)} rows</span>
            </button>
          ))}
        </div>
      ) : null}
      {extras.length >= MAX_EXTRA ? <p className="train-hint">That is the most you can add (5).</p> : null}
    </section>
  )
}
