import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { getTrainOptions, getTrainRun, preflightTraining, startTraining, type TrainConfig, type TrainMethod, type TrainOptions } from '../../api'
import { GlossaryButton, Term } from '../../components/Term'
import { useServing } from '../../hooks/useServing'
import { formatCount } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { CopyBlock } from '../run/parts'
import { DataChecks } from './DataChecks'
import { METHOD_LABEL, buildConfig, configProblems, derivedSteps, nameProblem, rangeOf, suffixName } from './fields'
import { LooseNumber } from './LooseNumber'
import { BaselinesPanel, EstimatePanel, Warnings } from './parts'
import { useGpuMemoryGb, usePreflight } from './usePreflight'
import { AdvancedTable, SettingsFields, SettingsTable } from './SettingsFields'
import { AdvancedSettings } from './AdvancedSettings'
import { DataIssues } from './DataIssues'
import { ExtraDatasets } from './ExtraDatasets'
import { LrFinder } from './LrFinder'
import { withLearningRate } from './lrMath'
import { PresetsMenu } from './PresetsMenu'
import { useIssues } from './useIssues'
import { Variations } from './Variations'
import './train.css'

const STEPS = ['Goal', 'Data', 'Settings', 'Review'] as const

function Stepper({ step, reached, onGo }: { step: number; reached: number; onGo: (step: number) => void }) {
  return (
    <ol className="train-stepper" aria-label="Steps">
      {STEPS.map((label, index) => (
        <li key={label}>
          <button
            type="button"
            className={index === step ? 'on' : index < step ? 'done' : ''}
            aria-current={index === step ? 'step' : undefined}
            disabled={index > reached}
            onClick={() => onGo(index)}
          >
            <b>{index + 1}</b>
            {label}
          </button>
        </li>
      ))}
    </ol>
  )
}

export function NewRunPage() {
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const { servedModel } = useServing()
  const memoryGb = useGpuMemoryGb()
  const [options, setOptions] = useState<TrainOptions | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [step, setStep] = useState(0)
  const [reached, setReached] = useState(0)
  const [config, setConfig] = useState<TrainConfig | null>(null)
  const [nameTouched, setNameTouched] = useState(false)
  const [preset, setPreset] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    getTrainOptions()
      .then((res) => {
        setOptions(res)
        const from = params.get('from')
        if (from) {
          getTrainRun(from)
            .then((detail) => {
              const { mode: _mode, lr_find: _lr, ...rest } = detail.config
              const usable = res.models.some((item) => item.id === rest.base_model && item.installed && !item.blocker)
              if (!usable) {
                setError('The model that run started from is not available, so its settings cannot be loaded.')
                return
              }
              setConfig({ ...rest, name: suffixName(rest.name) })
              setNameTouched(true)
              setReached(3)
            })
            .catch((err: unknown) => setError(errorMessage(err)))
          return
        }
        const model = res.models.find((item) => item.id === params.get('model') && !item.blocker && item.installed)
        if (!model) return
        const dataset = res.datasets.find((item) => item.id === params.get('dataset') && item.trainers.includes(model.trainer))
        const method = model.methods[0]
        setConfig(buildConfig(res, model.id, dataset?.id ?? '', method, dataset ? `${model.id}-${dataset.id}` : ''))
      })
      .catch((err: unknown) => setError(errorMessage(err)))
    // Deep link values are read once, when the options arrive.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const model = options?.models.find((item) => item.id === config?.base_model) ?? null
  const datasets = useMemo(() => (model && options ? options.datasets.filter((item) => item.trainers.includes(model.trainer)) : []), [model, options])
  const dataset = datasets.find((item) => item.id === config?.dataset_id) ?? null
  const closedTask = dataset?.task === 'categorize' || dataset?.task === 'route' // a fixed set of labels
  const nameIssue = config ? nameProblem(config.name, config.base_model) : null
  const goalOk = Boolean(config && model && dataset && config.method && !nameIssue)
  const problems = config && options ? configProblems(config, options.limits) : []
  const dataProblems = problems.filter((text) => /^(Validation share|Rows to use)/.test(text))
  const preflightConfig = config && goalOk ? config : config && dataset && model ? { ...config, name: 'preview-run' } : null
  const { preflight, error: preflightError, loading, replace } = usePreflight(preflightConfig, step >= 1 && Boolean(dataset) && problems.length === 0)
  const found = useIssues(preflightConfig, step === 1 && Boolean(dataset) && dataProblems.length === 0)

  const served = servedModel ?? (typeof options?.gpu.serving === 'string' ? options.gpu.serving : options?.gpu.serving ? 'a model' : null)
  const gpuBusy = options?.gpu.scoring ? 'A score is running' : options?.gpu.training ? 'Another training run is going' : null

  function pickModel(id: string) {
    if (!options) return
    const next = options.models.find((item) => item.id === id)
    if (!next) return
    const method = config && next.methods.includes(config.method) ? config.method : next.methods[0]
    const keepDataset = next.trainer && options.datasets.some((item) => item.id === config?.dataset_id && item.trainers.includes(next.trainer)) ? (config?.dataset_id ?? '') : ''
    const name = nameTouched && config ? config.name : keepDataset ? `${id}-${keepDataset}` : ''
    setPreset(null)
    setConfig(buildConfig(options, id, keepDataset, method, name, config?.data))
  }

  function pickMethod(method: TrainMethod) {
    if (!options || !config) return
    setPreset(null)
    setConfig(buildConfig(options, config.base_model, config.dataset_id, method, config.name, config.data))
  }

  function pickDataset(id: string) {
    if (!config) return
    setConfig({ ...config, dataset_id: id, name: nameTouched ? config.name : `${config.base_model}-${id}` })
  }

  function edit(next: TrainConfig) {
    setPreset(null)
    setConfig(next)
  }

  async function applyPreset(id: string) {
    if (!config || !preflightConfig) return
    setError(null)
    try {
      const res = await preflightTraining(preflightConfig, id)
      setConfig({ ...res.config, name: config.name })
      replace(res)
      setPreset(id)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function start(stopServer: boolean) {
    if (!config) return
    setBusy(true)
    setError(null)
    try {
      const res = await startTraining(config, stopServer)
      navigate(`/train/${res.run.id}`)
    } catch (err) {
      setError(errorMessage(err))
      setBusy(false)
    }
  }

  function go(next: number) {
    setStep(next)
    setReached((value) => Math.max(value, next))
  }

  const stepOk = step === 0 ? goalOk : step === 1 ? dataProblems.length === 0 && Boolean(preflight) : step === 2 ? problems.length === 0 && Boolean(preflight?.ok) : true
  const rows = preflight?.data.train_rows ?? null
  const steps = config ? derivedSteps(config, rows) : null
  const startBlocked = !preflight?.ok || problems.length > 0 || Boolean(gpuBusy) || busy

  return (
    <div className="train-page train-wizard">
      <Link className="back-link" to="/train">← Train</Link>
      <header className="page-head">
        <div>
          <h1>New training run</h1>
        </div>
        <GlossaryButton />
      </header>
      {error ? <div className="banner">{error}</div> : null}
      {!options && !error ? <p className="muted">Loading…</p> : null}
      {options ? (
        <>
          <Stepper step={step} reached={reached} onGo={setStep} />

          {step === 0 ? (
            <div className="train-step">
              <section className="panel train-card">
                <h2>Base model</h2>
                <div className="train-choices" role="radiogroup" aria-label="Base model">
                  {options.models.map((item) => {
                    const reason = item.blocker ?? (item.installed ? null : 'Not downloaded yet')
                    return (
                      <label key={item.id} className={`train-choice${config?.base_model === item.id ? ' on' : ''}${reason ? ' off' : ''}`} title={reason ?? undefined}>
                        <input type="radio" name="base-model" checked={config?.base_model === item.id} disabled={Boolean(reason)} onChange={() => pickModel(item.id)} />
                        <strong>{item.name}</strong>
                        <span className="muted">{item.params_b} B parameters · {item.methods.map((m) => METHOD_LABEL[m]).join(' or ')}</span>
                        {item.trained_from ? <span className="muted">Tuned from {item.trained_from.base_model}</span> : null}
                        {reason ? <span className="train-choice-off">Unavailable</span> : null}
                      </label>
                    )
                  })}
                </div>
              </section>
              {model ? (
                <section className="panel train-card">
                  <h2>Dataset</h2>
                  {datasets.length === 0 ? <p className="muted">No dataset has a task this model can learn.</p> : null}
                  <div className="train-choices" role="radiogroup" aria-label="Dataset">
                    {datasets.map((item) => (
                      <label key={item.id} className={`train-choice${config?.dataset_id === item.id ? ' on' : ''}`}>
                        <input type="radio" name="dataset" checked={config?.dataset_id === item.id} onChange={() => pickDataset(item.id)} />
                        <strong>{item.name}</strong>
                        <span className="muted">{item.task} · {formatCount(item.train_rows)} rows</span>
                      </label>
                    ))}
                  </div>
                </section>
              ) : null}
              {model && config ? (
                <section className="panel train-card">
                  <h2>Method</h2>
                  <div className="train-choices" role="radiogroup" aria-label="Method">
                    {model.methods.map((item) => (
                      <label key={item} className={`train-choice${config.method === item ? ' on' : ''}`}>
                        <input type="radio" name="method" checked={config.method === item} onChange={() => pickMethod(item)} />
                        <strong>{item === 'lora' ? <Term id="lora">LoRA</Term> : <Term id="fullFinetune">Full fine-tune</Term>}</strong>
                        <span className="muted">{item === 'lora' ? 'Trains a small add-on; light on memory.' : 'Updates every weight.'}</span>
                      </label>
                    ))}
                  </div>
                  {model.methods.length === 1 ? <p className="muted">This is the only method this model supports.</p> : null}
                </section>
              ) : null}
              {config ? (
                <section className="panel train-card">
                  <h2>Result name</h2>
                  <div className="train-field">
                    <input
                      type="text"
                      aria-label="Result name"
                      aria-invalid={Boolean(nameIssue)}
                      value={config.name}
                      onChange={(event) => {
                        setNameTouched(true)
                        setConfig({ ...config, name: event.target.value })
                      }}
                    />
                    <span className={nameIssue && config.name ? 'train-hint bad' : 'train-hint'}>
                      {nameIssue && config.name ? nameIssue : nameIssue ? 'Lowercase letters, digits, - and _' : 'Looks good'}
                    </span>
                  </div>
                </section>
              ) : null}
            </div>
          ) : null}

          {step === 1 && config ? (
            <div className="train-step">
              <section className="panel train-card">
                <h2>Rows</h2>
                <div className="train-grid">
                  <div className="train-field">
                    <div className="train-field-label"><Term id="valSplit">Validation share</Term> (%)</div>
                    <LooseNumber
                      label="Validation share (%)"
                      value={Math.round(config.data.val_fraction * 1000) / 10}
                      range={(() => {
                        const r = rangeOf(options.limits, 'val_fraction')
                        return r ? { min: r.min * 100, max: r.max * 100 } : null
                      })()}
                      step={0.5}
                      onChange={(value) => value != null && edit({ ...config, data: { ...config.data, val_fraction: value / 100 } })}
                    />
                  </div>
                  {closedTask ? (
                    <>
                      <div className="train-field">
                        <div className="train-field-label"><Term id="stratifiedSplit">Validation rows</Term></div>
                        <select
                          aria-label="How validation rows are picked"
                          value={config.data.val_split ?? 'random'}
                          onChange={(event) => edit({ ...config, data: { ...config.data, val_split: event.target.value === 'stratified' ? 'stratified' : undefined } })}
                        >
                          <option value="random">Picked at random</option>
                          <option value="stratified">Same label mix as training</option>
                        </select>
                      </div>
                      <div className="train-field">
                        <div className="train-field-label">Training sample distribution</div>
                        <select
                          aria-label="Training sample distribution"
                          value={config.data.sampling ?? 'proportional'}
                          onChange={(event) => edit({ ...config, data: { ...config.data, sampling: event.target.value === 'balanced' ? 'balanced' : 'proportional' } })}
                        >
                          <option value="proportional">Keep the dataset's label proportions</option>
                          <option value="balanced">Balance labels as evenly as possible</option>
                        </select>
                        <span className="train-hint">
                          Affects training rows only. Test and Gold stay unchanged.
                          {config.data.sampling === 'balanced' && config.data.limit == null ? ' With All rows, each label is capped at the smallest label count.' : ''}
                        </span>
                      </div>
                    </>
                  ) : null}
                  <div className="train-field">
                    <div className="train-field-label">Rows to use</div>
                    <LooseNumber
                      label="Rows to use"
                      value={config.data.limit}
                      range={rangeOf(options.limits, 'limit')}
                      step={100}
                      blankText="All rows"
                      onChange={(value) => edit({ ...config, data: { ...config.data, limit: value } })}
                    />
                    <span className="train-hint">Leave blank to use every row</span>
                  </div>
                  <div className="train-field">
                    <div className="train-field-label"><Term id="seed">Seed</Term></div>
                    <LooseNumber
                      label="Seed"
                      value={config.data.seed}
                      range={{ min: 0, max: 2147483647 }}
                      step={1}
                      onChange={(value) => value != null && Number.isInteger(value) && edit({ ...config, data: { ...config.data, seed: value } })}
                    />
                  </div>
                </div>
                {dataProblems.map((text) => (
                  <p key={text} className="train-hint bad">{text}</p>
                ))}
              </section>
              <ExtraDatasets config={config} options={options} onChange={edit} />
              {preflightError ? <div className="banner">{preflightError}</div> : null}
              <DataIssues config={config} issues={found.issues} error={found.error} loading={loading || found.loading} preflight={preflight} onChange={edit} />
              <DataChecks preflight={preflight} maxLen={config.hyper.max_len} />
            </div>
          ) : null}

          {step === 2 && config ? (
            <div className="train-step train-settings">
              <div className="train-settings-main">
                <div className="train-presets" role="group" aria-label="Presets">
                  {options.presets.map((item) => (
                    <button key={item.id} type="button" className={preset === item.id ? 'btn active' : 'btn'} title={item.description} aria-pressed={preset === item.id} onClick={() => void applyPreset(item.id)}>
                      {item.name}
                    </button>
                  ))}
                  <span className="muted">{options.presets.find((item) => item.id === preset)?.description ?? 'Start from a preset, then adjust.'}</span>
                  <PresetsMenu config={config} onApply={edit} />
                </div>
                <SettingsFields config={config} limits={options.limits} onChange={edit} />
                <LrFinder config={config} onUse={(lr) => edit(withLearningRate(config, lr))} />
                <AdvancedSettings config={config} options={options} onChange={edit} onPickModel={pickModel} />
                <div className="panel train-derived" aria-label="Derived numbers">
                  <div><span className="k"><Term id="effectiveBatch">Effective batch</Term></span><b>{steps ? formatCount(steps.effective) : '—'}</b><span className="muted">{config.hyper.micro_batch} × {config.hyper.grad_accum}</span></div>
                  <div><span className="k">Steps per epoch</span><b>{steps ? formatCount(steps.perEpoch) : '—'}</b></div>
                  <div><span className="k">Total steps</span><b>{steps ? formatCount(steps.total) : '—'}</b><span className="muted">{config.hyper.epochs} epochs</span></div>
                </div>
              </div>
              <aside className="train-settings-side">
                <EstimatePanel preflight={preflight} loading={loading} error={preflightError} memoryGb={memoryGb} />
              </aside>
            </div>
          ) : null}

          {step === 3 && config ? (
            <div className="train-step">
              <section className="panel train-card train-review">
                <h2>Review</h2>
                <table className="train-kv">
                  <tbody>
                    <tr><td>Base model</td><td>{model?.name ?? config.base_model}</td></tr>
                    <tr><td>Dataset</td><td>{dataset?.name ?? config.dataset_id}</td></tr>
                    <tr><td>Method</td><td>{METHOD_LABEL[config.method]}</td></tr>
                    <tr><td>Result name</td><td className="mono">{config.name}</td></tr>
                    <tr><td>Rows</td><td>{preflight ? `${formatCount(preflight.data.train_rows)} to learn from, ${formatCount(preflight.data.val_rows)} to check progress` : '—'}</td></tr>
                    <tr><td><Term id="seed">Seed</Term></td><td className="mono">{config.data.seed}</td></tr>
                  </tbody>
                </table>
              </section>
              {preflight?.baselines ? <BaselinesPanel baselines={preflight.baselines} /> : null}
              <SettingsTable config={config} />
              <AdvancedTable config={config} />
              <EstimatePanel preflight={preflight} loading={loading} error={preflightError} memoryGb={memoryGb} />
              <p className="muted">These settings are saved with the run, so it can be repeated exactly later.</p>
              <details className="advanced">
                <summary>Same run from the command line</summary>
                <CopyBlock title="Config file" sub text={JSON.stringify(config, null, 2)} />
                <p className="muted">Save it as run.json, then use dgxlab train start --config run.json</p>
              </details>
              <Variations key={config.name} config={config} options={options} preflight={preflight} blocked={startBlocked} />
              {preflight ? <Warnings warnings={[]} blockers={preflight.ok ? [] : preflight.blockers} /> : null}
              {gpuBusy ? <div className="banner warn">{gpuBusy}. Wait for it to finish, then start.</div> : null}
              {served && !gpuBusy ? <div className="banner warn">{served === 'a model' ? 'A model is' : `${served} is`} being served. Training needs the whole GPU, so the server has to stop first.</div> : null}
            </div>
          ) : null}

          <footer className="train-nav">
            <button type="button" className="btn" disabled={step === 0} onClick={() => go(step - 1)}>Back</button>
            {step < 3 ? (
              <button type="button" className="btn solid" disabled={!stepOk} onClick={() => go(step + 1)}>Next</button>
            ) : served ? (
              <button type="button" className="btn solid" disabled={startBlocked} onClick={() => void start(true)}>Stop the server and start</button>
            ) : (
              <button type="button" className="btn solid" disabled={startBlocked} onClick={() => void start(false)}>Start training</button>
            )}
          </footer>
        </>
      ) : null}
    </div>
  )
}
