import { useState } from 'react'
import type { ArenaLog, LiveModel } from '../../api'
import { ModelSettings } from './ModelSettings'
import { SeriesResult, type SeriesState } from './SeriesResult'
import { randomSeed } from './util'

export function PlayPanel({
  models,
  modelId,
  onModel,
  isReady,
  blocker,
  busy,
  seed,
  onSeed,
  onPlayOne,
  onPlaySeries,
  onStop,
  series,
  onReplay,
}: {
  models: LiveModel[]
  modelId: string
  onModel: (id: string) => void
  isReady: (model: LiveModel) => boolean
  blocker: string | null
  busy: boolean
  seed: string
  onSeed: (value: string) => void
  onPlayOne: () => void
  onPlaySeries: (count: number) => void
  onStop: () => void
  series: SeriesState | null
  onReplay: (row: ArenaLog) => void
}) {
  const [count, setCount] = useState(5)
  const selected = models.find((item) => item.id === modelId)
  const canPlay = !busy && Boolean(selected) && Boolean(selected && isReady(selected))
  const seedBad = seed.trim() !== '' && !/^\d{1,9}$/.test(seed.trim())

  return (
    <div className="arena-panel-body">
      <label className="field">
        Model
        <select data-testid="arena-model" value={modelId} onChange={(event) => onModel(event.target.value)} disabled={busy || !models.length}>
          {models.length ? (
            models.map((item) => (
              <option key={item.id} value={item.id} disabled={!isReady(item)}>
                {item.name}{isReady(item) ? '' : ' (not ready)'}
              </option>
            ))
          ) : (
            <option value="">None</option>
          )}
        </select>
      </label>
      {blocker ? <div className="banner warn" role="status">{blocker}</div> : null}
      {selected?.runtime?.device === 'cpu' ? (
        <div className="banner warn" role="status">
          Laya is loaded on CPU and will make slower moves. Stop GPU-heavy work and restart the model before playing.
        </div>
      ) : null}
      <div className="arena-seed-row">
        <label className="field" title="The same seed draws the same boards and pellets. Leave empty for a random one.">
          Seed
          <input
            data-testid="arena-seed"
            inputMode="numeric"
            placeholder="random"
            value={seed}
            disabled={busy}
            onChange={(event) => onSeed(event.target.value)}
          />
        </label>
        <button className="btn" type="button" title="Pick a new seed" disabled={busy} onClick={() => onSeed(String(randomSeed()))}>
          Re-roll
        </button>
        {seed ? (
          <button className="btn" type="button" title="Use a random seed each time" disabled={busy} onClick={() => onSeed('')}>
            Clear
          </button>
        ) : null}
      </div>
      {seedBad ? <p className="arena-error-text">A seed is a whole number.</p> : null}
      <div className="arena-actions">
        <button className="btn solid" type="button" data-testid="arena-play" disabled={!canPlay || seedBad} onClick={onPlayOne}>
          {busy && !series ? 'Playing' : 'Play'}
        </button>
        <div className="arena-series-control">
          <button
            className="btn"
            type="button"
            data-testid="arena-play-series"
            disabled={!canPlay || seedBad}
            onClick={() => onPlaySeries(count)}
            title="Play several matches in a row; match i uses seed + i"
          >
            {busy && series ? 'Playing series' : 'Play series'}
          </button>
          <label className="arena-count" title="Matches in the series, 1 to 20">
            <span className="muted">×</span>
            <input
              type="number"
              aria-label="Matches in the series"
              data-testid="arena-series-count"
              min={1}
              max={20}
              value={count}
              disabled={busy}
              onChange={(event) => setCount(Math.max(1, Math.min(20, Number(event.target.value) || 1)))}
            />
          </label>
        </div>
        {busy ? (
          <button className="btn" type="button" data-testid="arena-stop" onClick={onStop}>
            Stop
          </button>
        ) : null}
      </div>
      {series ? <SeriesResult series={series} onReplay={onReplay} /> : null}
      <ModelSettings key={selected?.id ?? 'none'} model={selected} disabled={busy} />
    </div>
  )
}
