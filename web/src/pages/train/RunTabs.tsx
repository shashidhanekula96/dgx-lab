import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { evaluateTraining, getTrainClasses, getTrainVerdict, type EvalSplit, type TrainClasses, type TrainVerdict } from '../../api'
import { GlossaryButton, Term } from '../../components/Term'
import { JobStatus, useJob } from '../../components/JobStatus'
import { formatCount, formatDuration, formatGb, formatMetric } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { CopyBlock, Stat } from '../run/parts'
import { METHOD_LABEL } from './fields'
import { useTrainOutlet } from './outlet'
import { AdvancedTable, SettingsTable } from './SettingsFields'
import { DataFixes } from './DataReport'
import { LrChart } from './LrChart'
import { lrText } from './lrMath'
import { formatEnergy } from './trainFormat'
import { Bar } from './parts'

export function SettingsTab() {
  const { detail } = useTrainOutlet()
  return (
    <>
      <div className="train-tab-head">
        <p className="muted">{detail.settings_label}</p>
        <GlossaryButton />
      </div>
      <SettingsTable config={detail.config} />
      <AdvancedTable config={detail.config} />
    </>
  )
}

const short = (value: string | null | undefined, n = 12) => (value ? value.slice(0, n) : '—')

/** What the run was given, frozen at the start. The one place hashes and versions are shown. */
export function DataTab() {
  const { detail } = useTrainOutlet()
  const { config, provenance, status, repro_command: repro } = detail
  const perEpoch = config.hyper.epochs > 0 ? Math.round(status.total_steps / config.hyper.epochs) : null
  return (
    <>
      <section className="panel train-frozen">
        <h2>Data</h2>
        <table className="train-kv">
          <tbody>
            <tr><td>Dataset</td><td>{config.dataset_id}</td></tr>
            <tr><td>Rows to use</td><td>{config.data.limit == null ? 'All rows' : formatCount(config.data.limit)}</td></tr>
            <tr><td><Term id="valSplit">Validation share</Term></td><td>{(config.data.val_fraction * 100).toFixed(1).replace(/\.0$/, '')}%</td></tr>
            <tr><td><Term id="seed">Seed</Term></td><td className="mono">{config.data.seed}</td></tr>
            <tr><td>Method</td><td>{METHOD_LABEL[config.method]}</td></tr>
            <tr><td><Term id="effectiveBatch">Effective batch</Term></td><td className="mono">{config.hyper.micro_batch * config.hyper.grad_accum}</td></tr>
            <tr><td>Steps</td><td>{formatCount(status.total_steps)} in total{perEpoch ? `, about ${formatCount(perEpoch)} per epoch` : ''}</td></tr>
            <tr><td><Term id="maxLen">Max length</Term></td><td className="mono">{config.hyper.max_len}</td></tr>
          </tbody>
        </table>
      </section>
      <DataFixes config={config} report={detail.data_report} datasetName={(id) => id} />
      <section className="panel train-frozen" aria-label="Provenance">
        <h2>Provenance</h2>
        <table className="train-kv">
          <tbody>
            {Object.entries(provenance.dataset_sha256).map(([split, sha]) => (
              <tr key={split}><td>Dataset {split} fingerprint</td><td className="mono" title={sha ?? undefined}>{short(sha, 16)}</td></tr>
            ))}
            <tr><td>Base model revision</td><td className="mono">{short(provenance.base_revision, 16)}</td></tr>
            <tr><td>Code version</td><td className="mono">{short(provenance.git_commit, 12)}</td></tr>
            <tr><td>Settings fingerprint</td><td className="mono" title={provenance.config_sha}>{short(provenance.config_sha, 16)}</td></tr>
            {Object.entries(provenance.packages).map(([name, version]) => (
              <tr key={name}><td>Package {name}</td><td className="mono">{version}</td></tr>
            ))}
          </tbody>
        </table>
      </section>
      <CopyBlock title="Repeat this run" text={repro} />
    </>
  )
}

const refId = (value: TrainVerdict['base']): string | null =>
  typeof value === 'string' ? value : value?.run_id ?? null

function Evaluate({ runId }: { runId: string }) {
  const [split, setSplit] = useState<EvalSplit>('test')
  const [jobId, setJobId] = useState<string | null>(null)
  const [verdict, setVerdict] = useState<TrainVerdict | null>(null)
  const [error, setError] = useState<string | null>(null)
  const job = useJob(jobId, (done) => {
    if (done.status === 'succeeded') void loadVerdict(split)
  })

  function loadVerdict(which: EvalSplit) {
    return getTrainVerdict(runId, which)
      .then(setVerdict)
      .catch(() => setVerdict(null))
  }

  useEffect(() => {
    setVerdict(null)
    void loadVerdict(split)
    // The verdict is read again whenever the split changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId, split])

  async function start() {
    setError(null)
    try {
      const res = await evaluateTraining(runId, split)
      setJobId(res.job.id)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  const running = job != null && (job.status === 'queued' || job.status === 'running')
  const left = verdict ? refId(verdict.base) : null
  const right = verdict ? refId(verdict.tuned) : null
  return (
    <>
      <section className="panel train-eval">
        <h2>Evaluate vs base</h2>
        <div className="train-eval-controls">
          <label className="train-field">
            <span className="train-field-label">Split</span>
            <select aria-label="Split" value={split} onChange={(event) => setSplit(event.target.value as EvalSplit)}>
              <option value="test">Test</option>
              <option value="gold">Gold</option>
            </select>
          </label>
          <button type="button" className="btn solid" disabled={running} onClick={() => void start()}>Evaluate vs base</button>
        </div>
        {error ? <div className="banner">{error}</div> : null}
        <JobStatus job={job} showLog={false} />
        {verdict?.ready ? (
          <div className="train-verdict" role="status">
            <p>{verdict.text}</p>
            <p className="muted">
              {verdict.metric ? `${verdict.metric.replaceAll('_', ' ')} change ` : 'Change '}
              <strong>{verdict.delta == null ? '—' : `${verdict.delta > 0 ? '+' : ''}${formatMetric(verdict.delta)}`}</strong>
              {verdict.significant == null ? '' : verdict.significant ? ' · a real difference' : ' · within noise'}
            </p>
            {left && right ? <Link className="btn" to={`/leaderboard/diff?left=${left}&right=${right}`}>Compare diff</Link> : null}
          </div>
        ) : null}
      </section>
      <ByClass runId={runId} split={split} evaluated={verdict?.ready ? right ?? '' : null} running={running} onEvaluate={() => void start()} />
    </>
  )
}

const ratio = (value: number | undefined) => (value == null ? '—' : formatMetric(value, 2))

/** Per-label recall and F1 of tuned and base, weakest label first, and the tuned model's most common mix-ups. */
function ByClass({ runId, split, evaluated, running, onEvaluate }: {
  runId: string
  split: EvalSplit
  /** The tuned score the verdict uses, or null while base and tuned are not both scored. */
  evaluated: string | null
  running: boolean
  onEvaluate: () => void
}) {
  // Read again when the split changes or a new tuned score lands; an answer for an older key is not shown.
  const key = `${runId}|${split}|${evaluated}`
  const [loaded, setLoaded] = useState<{ key: string; report: TrainClasses | null } | null>(null)
  const report = loaded?.key === key ? loaded.report : null

  useEffect(() => {
    let stop = false
    getTrainClasses(runId, split)
      .then((next) => { if (!stop) setLoaded({ key, report: next }) })
      .catch(() => { if (!stop) setLoaded({ key, report: null }) })
    return () => { stop = true }
  }, [key, runId, split])

  if (!report || !report.labels) return null
  if (!report.ready) {
    return (
      <section className="panel train-eval" aria-label="By class">
        <h2>By class</h2>
        <p className="muted">{evaluated == null ? `Not evaluated on ${split} yet. Evaluate the tuned model against the base to see how each label does.` : report.reason}</p>
        {evaluated == null ? <button type="button" className="btn" disabled={running} onClick={onEvaluate}>Evaluate on {split === 'test' ? 'Test' : 'Gold'}</button> : null}
      </section>
    )
  }
  const tuned = new Map(report.tuned.labels.map((item) => [item.label, item]))
  const base = new Map(report.base.labels.map((item) => [item.label, item]))
  return (
    <section className="panel train-eval train-classes" aria-label="By class">
      <h2>By class</h2>
      <p className="muted">
        Accuracy {ratio(report.tuned.accuracy)} tuned, {ratio(report.base.accuracy)} base · <Term id="macroF1" /> {ratio(report.tuned.macro_f1)} tuned, {ratio(report.base.macro_f1)} base · {formatCount(report.tuned.n)} rows. Weakest labels first.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Label</th><th>Rows</th>
              <th><Term id="classRecall" /> tuned</th><th>base</th>
              <th><Term id="classF1" /> tuned</th><th>base</th>
              <th><Term id="classPrecision">Precision</Term> tuned</th>
              <th aria-label="Tuned F1 bar" />
            </tr>
          </thead>
          <tbody>
            {report.worst_first.map((label) => {
              const t = tuned.get(label)
              const b = base.get(label)
              return (
                <tr key={label}>
                  <td>{label}</td>
                  <td>{formatCount(t?.support ?? b?.support ?? 0)}</td>
                  <td>{ratio(t?.recall)}</td><td className="muted">{ratio(b?.recall)}</td>
                  <td><strong>{ratio(t?.f1)}</strong></td><td className="muted">{ratio(b?.f1)}</td>
                  <td>{ratio(t?.precision)}</td>
                  <td className="train-classes-bar"><Bar value={t?.f1 ?? 0} max={1} tone={(t?.f1 ?? 0) < 0.5 ? 'fail' : (t?.f1 ?? 0) < 0.8 ? 'warn' : 'ok'} label={`${label}: F1 ${ratio(t?.f1)}`} /></td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <h3><Term id="confusion">Most confused labels</Term></h3>
      {report.confused.length === 0 ? (
        <p className="muted">The tuned model made no mistakes on these rows.</p>
      ) : (
        <ul className="train-confused">
          {report.confused.map((pair) => (
            <li key={`${pair.true}\u0000${pair.predicted}`}>
              <span>{pair.true}</span> → <span>{pair.predicted || 'no clear label'}</span> <strong>{formatCount(pair.count)}</strong>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export function ResultsTab() {
  const { detail } = useTrainOutlet()
  const { summary, result, status } = detail
  const lr = detail.lr_find
  if (lr) {
    return (
      <section className="panel train-card" aria-label="Learning rate test">
        <h2>Learning rate test</h2>
        <LrChart curve={lr.curve} suggested={lr.suggested_lr} />
        <p>{lr.suggested_lr ? <>Suggested learning rate: <strong>{lrText(lr.suggested_lr)}</strong></> : 'The curve has no clear low point.'}</p>
        <Link className="btn" to={`/train/new?from=${summary.id}`}>Use these settings</Link>
      </section>
    )
  }
  if (status.state !== 'succeeded' || !result) {
    return (
      <section className="panel train-card">
        <p className="muted">
          {status.state === 'failed' ? 'This run failed, so there is no result.' : status.state === 'cancelled' || status.state === 'interrupted' ? 'This run stopped before it finished. Resume it to get a result.' : 'Results appear when the run finishes.'}
        </p>
      </section>
    )
  }
  const best = result.best
  const modelId = result.model_id ?? summary.result_model_id
  return (
    <>
      <section className="panel train-card">
        <h2>Result</h2>
        <div className="metrics train-result">
          <Stat label="Best validation" value={best?.val_loss != null ? `loss ${formatMetric(best.val_loss)}` : '—'} hint={best?.val_score != null ? `${result.metric.replaceAll('_', ' ')} ${formatMetric(best.val_score)}` : best ? `at step ${best.step.toLocaleString()}` : undefined} />
          <Stat label="Time" value={formatDuration(result.seconds)} />
          <Stat label="Energy" value={formatEnergy(result.energy_j)} />
          <Stat label="Peak memory" value={result.peak_mem_gb != null ? formatGb(result.peak_mem_gb) : '—'} />
        </div>
        {result.notes.length ? (
          <ul className="train-notes">
            {result.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        ) : null}
      </section>
      {modelId ? (
        <>
          <section className="panel train-card">
            <h2>Your new model</h2>
            <p><strong>{modelId}</strong> is in your models and ready to serve.</p>
            <div className="train-links">
              <Link className="btn" to="/models">Open in Models</Link>
              <Link className="btn" to={`/run?model=${encodeURIComponent(modelId)}&dataset=${encodeURIComponent(summary.dataset_id)}`}>Score it on Run</Link>
            </div>
          </section>
          <Evaluate runId={summary.id} />
        </>
      ) : null}
    </>
  )
}
