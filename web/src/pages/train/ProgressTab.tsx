import { trainActive } from '../../api'
import { formatCount, formatDuration, formatGb, formatMetric } from '../../lib/format'
import { Stat } from '../run/parts'
import '../run/live.css'
import { coach } from './coach'
import { Bar } from './parts'
import { PHASE_LABEL, STATE_LABEL } from './trainState'
import { useTrainOutlet } from './outlet'
import { TrainLineChart } from './TrainCharts'

const expo = (value: number) => (value === 0 ? '0' : value.toExponential(0).replace('e-', 'e−'))

export function ProgressTab() {
  const { detail, metrics } = useTrainOutlet()
  const { summary, status, config, result } = detail
  const active = trainActive(status.state)
  const steps = metrics?.steps ?? []
  const evals = metrics?.evals ?? []
  const last = steps[steps.length - 1]
  const percent = status.total_steps > 0 ? Math.min(100, Math.round((status.step / status.total_steps) * 100)) : 0
  const eta = active && status.step > 0 && summary.seconds ? (summary.seconds / status.step) * Math.max(0, status.total_steps - status.step) : null
  const speed = last?.tokens_per_s != null ? `${formatCount(Math.round(last.tokens_per_s))} tokens/s` : last?.rows_per_s != null ? `${last.rows_per_s.toFixed(1)} rows/s` : '—'
  const speedKey = steps.some((s) => s.tokens_per_s != null) ? 'tokens_per_s' : 'rows_per_s'
  const flags = coach(metrics, config.hyper.grad_clip)
  const valPoints = evals.filter((e) => e.val_loss != null).map((e): [number, number] => [e.step, e.val_loss as number])
  const best: [number, number] | null = status.best?.val_loss != null ? [status.best.step, status.best.val_loss] : null
  const checkpoints = result?.checkpoints ?? []
  const withData = (pick: (s: (typeof steps)[number]) => number | undefined): Array<[number, number]> =>
    steps.flatMap((s) => {
      const v = pick(s)
      return v == null ? [] : [[s.step, v] as [number, number]]
    })
  return (
    <>
      {status.error ? <div className="banner">{status.error}</div> : null}
      <section className={`panel live-panel train-live${active ? '' : ' idle'}`} aria-live="polite">
        <header className="live-panel-head">
          <div>
            <h2>{STATE_LABEL[status.state]}{status.phase && active ? ` · ${PHASE_LABEL[status.phase] ?? status.phase}` : ''}</h2>
          </div>
        </header>
        <div className="live-bar">
          <Bar value={status.step} max={Math.max(status.total_steps, 1)} label={`${percent}% of steps`} />
          <span>{status.step.toLocaleString()} / {status.total_steps.toLocaleString()} steps · {percent}%</span>
        </div>
        <div className="metrics live-stats">
          <Stat label="Step" value={`${status.step.toLocaleString()} / ${status.total_steps.toLocaleString()}`} />
          <Stat label="Epoch" value={`${Number.isInteger(status.epoch) ? status.epoch : status.epoch.toFixed(1)} of ${config.hyper.epochs}`} />
          <Stat label="Time left" value={eta != null ? formatDuration(eta) : '—'} hint={`${formatDuration(summary.seconds)} so far`} />
          <Stat label="Speed" value={speed} />
          <Stat label="GPU power" value={last?.gpu_w != null ? `${Math.round(last.gpu_w)} W` : '—'} />
          <Stat label="GPU memory" value={last?.mem_gb != null ? formatGb(last.mem_gb) : '—'} />
        </div>
      </section>

      <section className="panel train-coach" aria-label="Coach">
        <h2>What the curves say</h2>
        {flags.length === 0 ? (
          <p className="muted">{steps.length < 5 ? 'Not enough steps yet to say anything.' : 'Nothing worrying so far.'}</p>
        ) : (
          <ul>
            {flags.map((flag) => (
              <li key={flag.id} className={flag.level}>
                <strong>{flag.title}</strong>
                <span>{flag.text}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <div className="train-charts">
        <section className="panel">
          <h2>Loss</h2>
          <TrainLineChart
            label="Training loss over steps, with validation loss at each check"
            yLabel="Loss"
            lines={[{ name: 'Training loss', points: withData((s) => s.loss), kind: 'train' }]}
            evals={valPoints}
            evalName="Validation loss"
            best={best}
            xMax={status.total_steps}
            yFormat={(v) => formatMetric(v, v < 1 ? 2 : 1)}
          />
        </section>
        <section className="panel">
          <h2>Learning rate</h2>
          <TrainLineChart label="Learning rate over steps" yLabel="Learning rate" lines={[{ name: 'Learning rate', points: withData((s) => s.lr), kind: 'plain' }]} xMax={status.total_steps} yFormat={expo} />
        </section>
        <section className="panel">
          <h2>Speed</h2>
          <TrainLineChart label={speedKey === 'tokens_per_s' ? 'Tokens per second' : 'Rows per second'} yLabel={speedKey === 'tokens_per_s' ? 'Tokens/s' : 'Rows/s'} lines={[{ name: speedKey === 'tokens_per_s' ? 'Tokens per second' : 'Rows per second', points: withData((s) => s[speedKey]), kind: 'plain' }]} xMax={status.total_steps} />
        </section>
        <section className="panel">
          <h2>GPU power</h2>
          <TrainLineChart label="GPU power in watts" yLabel="Watts" lines={[{ name: 'GPU power', points: withData((s) => s.gpu_w), kind: 'power' }]} xMax={status.total_steps} />
        </section>
      </div>

      <section className="panel train-checkpoints">
        <h2>Checkpoints</h2>
        {checkpoints.length === 0 ? (
          <p className="muted">Saved checkpoints are listed here when the run finishes.</p>
        ) : (
          <table>
            <thead>
              <tr><th>Name</th><th>Step</th><th>Validation loss</th><th>Size</th><th /></tr>
            </thead>
            <tbody>
              {checkpoints.map((item) => (
                <tr key={item.name}>
                  <td className="mono">{item.name}</td>
                  <td>{item.step.toLocaleString()}</td>
                  <td>{formatMetric(item.val_loss)}</td>
                  <td>{item.size_mb >= 1024 ? formatGb(item.size_mb / 1024) : `${Math.round(item.size_mb)} MB`}</td>
                  <td>{item.best ? <span className="pill ok">Best</span> : null}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  )
}
