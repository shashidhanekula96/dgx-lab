import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import {
  getDatasets,
  getEvalKinds,
  getLibraries,
  getModelCards,
  planEvalSuite,
  CHAT_ENGINES,
  startEvalSuite,
  type DatasetCard,
  type EvalKind,
  type EvalKindId,
  type LibraryPack,
  type ModelCardDetail,
  type SuiteInput,
  type SuitePlan,
} from '../../api'
import { Term } from '../../components/Term'
import { useReadiness } from '../../hooks/useReadiness'
import { formatCount } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { metricLabel } from './meta'
import './evals.css'

const STEPS = ['What to measure', 'Datasets', 'Models', 'Review'] as const

function Stepper({ step, reached, onGo }: { step: number; reached: number; onGo: (step: number) => void }) {
  return (
    <ol className="evals-stepper" aria-label="Steps">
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

const servable = (model: ModelCardDetail) => model.installed && model.attachable && CHAT_ENGINES.has(model.engine) && model.modality !== 'vision'

/** Where a candidate runs, so the cost of a benchmark is visible before it starts. */
function EngineBadge({ model }: { model: ModelCardDetail }) {
  if (model.engine === 'ollama') return <span className="pill ok" title="Ollama loads it on demand; no swap">Ollama</span>
  if (model.engine === 'openai') {
    return <span className="pill ok" title={model.endpoint?.base_url}>{model.endpoint?.remote ? 'remote endpoint' : 'local endpoint'}</span>
  }
  return <span className="pill" title="The lab's vLLM server loads one GPU model at a time">vLLM · loads on GPU</span>
}

export function NewSuitePage() {
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const [kinds, setKinds] = useState<EvalKind[]>([])
  const [datasets, setDatasets] = useState<DatasetCard[]>([])
  const [models, setModels] = useState<ModelCardDetail[]>([])
  const [libraries, setLibraries] = useState<LibraryPack[]>([])
  const [kindId, setKindId] = useState<EvalKindId | ''>((params.get('kind') as EvalKindId) || '')
  const [datasetIds, setDatasetIds] = useState<string[]>([])
  const [split, setSplit] = useState<'gold' | 'test'>('gold')
  const [limit, setLimit] = useState('50')
  const [libraryId, setLibraryId] = useState('')
  const [candidates, setCandidates] = useState<string[]>([])
  const [judge, setJudge] = useState('')
  const [name, setName] = useState('')
  const [step, setStep] = useState(params.get('kind') ? 1 : 0)
  const [plan, setPlan] = useState<SuitePlan | null>(null)
  const [planError, setPlanError] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    Promise.all([getEvalKinds(), getDatasets(), getModelCards(), getLibraries()])
      .then(([kindList, datasetList, modelList, libraryList]) => {
        setKinds(kindList)
        setDatasets(datasetList.datasets)
        setModels(modelList.models)
        setLibraries(libraryList.libraries)
      })
      .catch((err) => setError(errorMessage(err)))
  }, [])

  const kind = kinds.find((item) => item.id === kindId) ?? null
  const choices = useMemo(() => datasets.filter((dataset) => kind?.tasks.includes(dataset.task)), [datasets, kind])
  const scorers = useMemo(() => libraries.filter((library) => kind && library.tasks.some((task) => kind.tasks.includes(task))), [libraries, kind])
  const scorer = scorers.find((library) => library.id === (libraryId || kind?.library_id)) ?? null
  const needsJudge = Boolean(scorer?.judge_mode)
  const runnable = useMemo(() => models.filter(servable), [models])
  const { byModel: ready } = useReadiness()

  // A kind from the link (and the starter flag) fills in sensible first choices once the catalog has loaded.
  useEffect(() => {
    if (!kind) return
    setLibraryId('')
    setDatasetIds(params.get('sample') ? [kind.sample_dataset] : [])
    setName(`${kind.label} · ${new Date().toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}`)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind?.id])
  useEffect(() => {
    if (!candidates.length && runnable.length) setCandidates([runnable[0].id])
    if (!judge && runnable.length) setJudge(runnable[runnable.length - 1].id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runnable.length])

  const stepOk = [
    Boolean(kind),
    datasetIds.length > 0 && (limit === '' || Number(limit) >= 1),
    candidates.length > 0 && (!needsJudge || Boolean(judge)),
    Boolean(plan) && !planError,
  ]
  const reached = stepOk.findIndex((ok) => !ok) === -1 ? STEPS.length - 1 : Math.max(step, stepOk.findIndex((ok) => !ok))

  const input: SuiteInput | null = kind
    ? {
        name: name || undefined,
        kind: kind.id,
        dataset_ids: datasetIds,
        models: candidates,
        judge_model: needsJudge ? judge : null,
        eval_split: split,
        limit: limit === '' ? null : Number(limit),
        library_id: libraryId || null,
      }
    : null

  // The review step asks the server to validate the exact request it would start.
  const inputKey = JSON.stringify(input)
  useEffect(() => {
    if (step !== 3 || !input) return
    setPlan(null)
    setPlanError('')
    planEvalSuite(input).then(setPlan).catch((err) => setPlanError(errorMessage(err)))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, inputKey])

  async function start() {
    if (!input) return
    setBusy(true)
    setError('')
    try {
      const job = await startEvalSuite(input)
      navigate(`/benchmark/${job.id}`)
    } catch (err) {
      setError(errorMessage(err))
      setBusy(false)
    }
  }

  const toggle = (list: string[], id: string) => (list.includes(id) ? list.filter((item) => item !== id) : [...list, id])

  return (
    <div className="evals-page">
      <Link className="back-link" to="/benchmark">← Benchmarks</Link>
      <header className="page-head">
        <div>
          <h1>New benchmark</h1>
          <p className="muted">{kind ? kind.summary : 'Choose what to measure, then the datasets, the models and, if needed, a judge.'}</p>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      <Stepper step={step} reached={reached} onGo={setStep} />

      {step === 0 ? (
        <section className="panel evals-card" aria-labelledby="kind-h">
          <h2 id="kind-h">What do you want to measure?</h2>
          <div className="evals-choices" role="radiogroup">
            {kinds.map((item) => (
              <label key={item.id} className={`evals-choice ${kindId === item.id ? 'on' : ''}`}>
                <input type="radio" name="kind" checked={kindId === item.id} onChange={() => setKindId(item.id)} />
                <strong>{item.label}</strong>
                <span>{item.summary}</span>
                <small className="muted">{item.needs_judge ? 'Scored by a judge model' : 'Scored exactly, no judge'}</small>
              </label>
            ))}
          </div>
        </section>
      ) : null}

      {step === 1 && kind ? (
        <section className="panel evals-card" aria-labelledby="data-h">
          <h2 id="data-h">Data</h2>
          {choices.length ? (
            <div className="evals-choices">
              {choices.map((dataset) => (
                <label key={dataset.id} className={`evals-choice ${datasetIds.includes(dataset.id) ? 'on' : ''}`}>
                  <input type="checkbox" checked={datasetIds.includes(dataset.id)} onChange={() => setDatasetIds(toggle(datasetIds, dataset.id))} />
                  <strong>
                    {dataset.name}
                    {dataset.id === kind.sample_dataset ? <span className="pill info">starter</span> : null}
                  </strong>
                  <span>{dataset.description}</span>
                  <small className="muted">
                    {dataset.splits ? `${formatCount(dataset.splits.gold)} gold · ${formatCount(dataset.splits.test)} test rows` : `${formatCount(dataset.rows)} rows`}
                    {dataset.ready ? '' : ' · built on first use'}
                  </small>
                </label>
              ))}
            </div>
          ) : (
            <p className="muted">
              No {kind.tasks.join(' or ')} datasets yet. Add one on <Link to="/datasets">Datasets</Link>.
            </p>
          )}
          <div className="evals-fields">
            <label>
              Split
              <select value={split} onChange={(event) => setSplit(event.target.value as 'gold' | 'test')}>
                <option value="gold">Held-out eval set (gold)</option>
                <option value="test">Test set</option>
              </select>
            </label>
            <label>
              Rows per dataset
              <input type="number" min={1} value={limit} placeholder="all" onChange={(event) => setLimit(event.target.value)} />
              <small className="muted">Leave empty for the whole split. 50 is quick for a first look.</small>
            </label>
            {scorers.length > 1 ? (
              <label>
                Scoring
                <select value={libraryId || kind.library_id} onChange={(event) => setLibraryId(event.target.value === kind.library_id ? '' : event.target.value)}>
                  {scorers.map((library) => (
                    <option key={library.id} value={library.id}>
                      {library.name}
                      {library.judge_mode ? ' (judge model)' : ''}
                    </option>
                  ))}
                </select>
                {scorer ? <small className="muted">{scorer.description}</small> : null}
              </label>
            ) : null}
          </div>
        </section>
      ) : null}

      {step === 2 && kind ? (
        <section className="panel evals-card" aria-labelledby="models-h">
          <h2 id="models-h">Models</h2>
          {runnable.length ? (
            <div className="evals-choices">
              {runnable.map((model) => (
                <label key={model.id} className={`evals-choice ${candidates.includes(model.id) ? 'on' : ''}`}>
                  <input type="checkbox" checked={candidates.includes(model.id)} onChange={() => setCandidates(toggle(candidates, model.id))} />
                  <strong>{model.name}</strong>
                  <span className="evals-badges">
                    <EngineBadge model={model} />
                    {ready[model.id] && !ready[model.id].ready && model.engine !== 'vllm' ? (
                      <span className="pill warn" title={ready[model.id].reason ?? undefined}>not reachable</span>
                    ) : null}
                    {kind.id === 'tools' ? (
                      <span className={`pill ${model.tool_calling === 'native' ? 'ok' : 'info'}`} title={model.tool_calling === 'native' ? 'vLLM parses tool calls' : 'Tools are described in the prompt'}>
                        {model.tool_calling === 'native' ? 'native tools' : 'tools in prompt'}
                      </span>
                    ) : null}
                    {model.reasoning ? <span className="pill info">reasoning</span> : null}
                    {model.params_b ? <span className="muted">{model.params_b}B</span> : null}
                  </span>
                </label>
              ))}
            </div>
          ) : (
            <p className="muted">
              No chat models yet. On <Link to="/models">Models</Link>, pull one into Ollama, connect an endpoint, or download one for vLLM.
            </p>
          )}
          {needsJudge && runnable.length ? (
            <div className="evals-fields">
              <div className="evals-field">
                {/* The glossary button cannot sit inside the label: a label names its first control. */}
                <span>
                  <label htmlFor="judge-model">Judge model</label> <Term id="judgeModel">(what is this?)</Term>
                </span>
                <select id="judge-model" value={judge} onChange={(event) => setJudge(event.target.value)}>
                  {runnable.map((model) => (
                    <option key={model.id} value={model.id}>{model.name}</option>
                  ))}
                </select>
                <small className={candidates.includes(judge) ? 'evals-warn' : 'muted'}>
                  {candidates.includes(judge)
                    ? 'This model is also a candidate. Models tend to rate their own answers higher; pick another judge if you can.'
                    : 'Runs once, after every candidate has answered. Use your strongest model.'}
                </small>
              </div>
            </div>
          ) : needsJudge ? null : (
            <p className="muted">These datasets are scored exactly; no judge model is needed.</p>
          )}
        </section>
      ) : null}

      {step === 3 && kind ? (
        <section className="panel evals-card" aria-labelledby="review-h">
          <h2 id="review-h">Review</h2>
          <div className="evals-fields">
            <label>
              Name
              <input value={name} onChange={(event) => setName(event.target.value)} maxLength={120} />
            </label>
          </div>
          <table className="evals-kv">
            <tbody>
              <tr><th>Measures</th><td>{kind.label}: {kind.headline.map(metricLabel).join(', ').toLowerCase()}</td></tr>
              <tr><th>Datasets</th><td>{datasetIds.join(', ')} · {split} split · {limit ? `${limit} rows each` : 'every row'}</td></tr>
              <tr><th>Models</th><td>{candidates.join(', ')}</td></tr>
              <tr><th>Judge</th><td>{needsJudge ? judge : 'none needed'}</td></tr>
              {plan ? (
                <tr>
                  <th>Work</th>
                  <td>
                    {plan.estimate.cells} runs · {plan.estimate.model_swaps} model {plan.estimate.model_swaps === 1 ? 'load' : 'loads'} ·{' '}
                    {formatCount(plan.estimate.candidate_calls)} answers
                    {plan.estimate.judge_rows ? ` · ${formatCount(plan.estimate.judge_rows)} answers to judge` : ''}
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
          {planError ? <div className="banner">{planError}</div> : null}
          {!plan && !planError ? <p className="muted">Checking the request…</p> : null}
          {plan?.warnings.map((warning) => (
            <div key={warning} className="banner warn">{warning}</div>
          ))}
          <details className="advanced">
            <summary>Request as JSON</summary>
            <pre className="full-text">{JSON.stringify(plan?.config ?? input, null, 2)}</pre>
          </details>
        </section>
      ) : null}

      <footer className="evals-nav">
        <button type="button" className="btn" disabled={step === 0} onClick={() => setStep(step - 1)}>
          Back
        </button>
        {step < 3 ? (
          <button type="button" className="btn solid" disabled={!stepOk[step]} onClick={() => setStep(step + 1)}>
            Next
          </button>
        ) : (
          <button type="button" className="btn solid" disabled={!stepOk[3] || busy} onClick={() => void start()}>
            {busy ? 'Starting…' : 'Start benchmark'}
          </button>
        )}
      </footer>
    </div>
  )
}
