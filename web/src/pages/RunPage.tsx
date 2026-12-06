import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  definedOnly,
  getModelCards,
  getPipeline,
  CHAT_ENGINES,
  getPrompts,
  mergeGeneration,
  runPipeline,
  settingsLabel,
  startSweep,
  updateModelSettings,
  type DatasetCard,
  type GenerationParams,
  type ModelCardDetail,
  type Job,
  type ModelCard,
  type PipelineResult,
  type PipelineSpec,
  type PromptTemplate,
  type Scorer,
  type SweepResult,
} from '../api'
import { GenerationSettingsForm } from '../components/GenerationSettings'
import { LivePanel } from './run/LivePanel'
import { JobStatus, useJob } from '../components/JobStatus'
import { StatusDot } from '../components/StatusDot'
import { useReadiness, type Ready } from '../hooks/useReadiness'
import { formatRows } from '../lib/format'
import { MODES, ROW_OPTIONS, SPLIT_HINT, SPLITS, errorMessage, parseRows, rowsParam, type Mode } from '../lib/terms'
import { RunOutcome, type Outcome } from './run/RunOutcome'
import './run.css'

/** Tasks a decision model answers natively; any other task needs the multiple-choice framing. */
const NATIVE_DECISION_TASKS = new Set(['categorize', 'route', 'probability'])
const SAVED_KEY = 'dgx-lab.run-form.v2'
const DEFAULT_ROWS = 100

type Saved = {
  models: string[]
  datasets: string[]
  split: string
  rows: number | null
}

const isEndpoint = (model: ModelCard) => CHAT_ENGINES.has(model.engine)
const isDecision = (model: ModelCard) => model.engine === 'laya' || model.engine === 'jev'
const canScore = (model: ModelCard, task: string) => model.tasks.length === 0 || model.tasks.includes(task)
const unique = (items: string[]) => [...new Set(items)]

function readSaved(): Partial<Saved> {
  try {
    return JSON.parse(localStorage.getItem(SAVED_KEY) ?? '{}') as Partial<Saved>
  } catch {
    return {}
  }
}

function listParam(params: URLSearchParams, key: string): string[] | undefined {
  const value = params.get(key)
  return value == null ? undefined : value.split(',').map((item) => item.trim()).filter(Boolean)
}

/** ?thinking=0|1 and ?concurrency=N from links on the Prompts tab. Everything else starts blank. */
function generationFromParams(params: URLSearchParams): GenerationParams {
  const out: GenerationParams = {}
  const thinking = params.get('thinking')
  if (thinking === '0' || thinking === '1') out.thinking = thinking === '1'
  const concurrency = Number(params.get('concurrency'))
  if (Number.isInteger(concurrency) && concurrency >= 1 && concurrency <= 64) out.concurrency = concurrency
  return out
}

/** Query string first (?model=a,b&dataset=x&split=&rows=, or the old limit= and library=), then the last form. */
function initialForm(params: URLSearchParams): Saved & { scorer: string; generation: GenerationParams; promptId: string } {
  const saved = readSaved()
  const split = params.get('split') ?? saved.split
  const rows = parseRows(params.get('rows') ?? params.get('limit'))
  return {
    models: listParam(params, 'model') ?? saved.models ?? [],
    datasets: listParam(params, 'dataset') ?? saved.datasets ?? [],
    split: split && (SPLITS as readonly string[]).includes(split) ? split : 'gold',
    rows: rows !== undefined ? rows : saved.rows !== undefined ? saved.rows : DEFAULT_ROWS,
    generation: generationFromParams(params),
    promptId: params.get('prompt') ?? '',
    scorer: params.get('library') ?? '',
  }
}

function toggle(list: string[], id: string): string[] {
  return list.includes(id) ? list.filter((item) => item !== id) : [...list, id]
}

function ModelPicker({ models, chosen, readiness, showReady, onToggle }: {
  models: ModelCard[]
  chosen: string[]
  readiness: Record<string, Ready>
  showReady: boolean
  onToggle: (id: string) => void
}) {
  return (
    <fieldset className="pick-list">
      <legend>Models</legend>
      {models.map((model) => {
        const ready = readiness[model.id]
        return (
          <label key={model.id} className="pick">
            <input type="checkbox" checked={chosen.includes(model.id)} onChange={() => onToggle(model.id)} />
            {model.name}
            {showReady && ready ? (
              <StatusDot tone={ready.ready ? 'ok' : 'warn'} label={ready.ready ? 'ready' : 'not ready'} title={ready.reason ?? undefined} />
            ) : null}
          </label>
        )
      })}
    </fieldset>
  )
}

function DatasetPicker({ datasets, chosen, loaded, onToggle }: {
  datasets: DatasetCard[]
  chosen: string[]
  loaded: boolean
  onToggle: (id: string) => void
}) {
  return (
    <fieldset className="pick-list">
      <legend>Datasets</legend>
      {loaded && datasets.length === 0 ? <span className="muted">No dataset matches the chosen models.</span> : null}
      {datasets.map((dataset) => (
        <label key={dataset.id} className="pick" title={dataset.ready ? dataset.description : 'Not built yet'}>
          <input type="checkbox" disabled={!dataset.ready} checked={chosen.includes(dataset.id)} onChange={() => onToggle(dataset.id)} />
          {dataset.name}
          <small>{dataset.task}</small>
        </label>
      ))}
    </fieldset>
  )
}

export function RunPage() {
  const [params] = useSearchParams()
  const [initial] = useState(() => initialForm(params))
  const [spec, setSpec] = useState<PipelineSpec | null>(null)
  const [prompts, setPrompts] = useState<PromptTemplate[]>([])
  const [modelIds, setModelIds] = useState(initial.models)
  const [datasetIds, setDatasetIds] = useState(initial.datasets)
  const [split, setSplit] = useState(initial.split)
  const [rows, setRows] = useState<number | null>(initial.rows)
  const [mode, setMode] = useState<Mode>('model')
  const [scorerId, setScorerId] = useState(initial.scorer)
  const [promptId, setPromptId] = useState(initial.promptId)
  const [generation, setGeneration] = useState<GenerationParams>(initial.generation)
  const [systemPrompt, setSystemPrompt] = useState('')
  const [cards, setCards] = useState<ModelCardDetail[]>([])
  const [notice, setNotice] = useState<string | null>(null)
  const [advancedOpen, setAdvancedOpen] = useState(Object.keys(initial.generation).length > 0)
  const [judgeModel, setJudgeModel] = useState('')
  const [multipleChoice, setMultipleChoice] = useState(false)
  const [skipExisting, setSkipExisting] = useState(true)
  const [job, setJob] = useState<{ id: string; batch: boolean } | null>(null)
  const [outcome, setOutcome] = useState<Outcome | null>(null)
  const [error, setError] = useState<string | null>(null)
  const readiness = useReadiness()
  const jobState = useJob(job?.id ?? null, onJobDone)

  useEffect(() => {
    getPipeline().then(setSpec).catch((err) => setError(errorMessage(err)))
    getPrompts().then((res) => setPrompts(res.prompts)).catch((err) => setError(errorMessage(err)))
    getModelCards().then((res) => setCards(res.models)).catch(() => setCards([]))
  }, [])

  useEffect(() => {
    const saved: Saved = { models: modelIds, datasets: datasetIds, split, rows }
    try {
      localStorage.setItem(SAVED_KEY, JSON.stringify(saved))
    } catch {
      // The form still works without browser storage.
    }
  }, [modelIds, datasetIds, split, rows])

  const modelMode = mode === 'model'
  const models = (spec?.models ?? []).filter((model) => model.attachable)
  const chosenModels = models.filter((model) => modelIds.includes(model.id))
  const datasetOptions = (spec?.datasets ?? []).filter(
    (dataset) => !modelMode || chosenModels.length === 0 || chosenModels.some((model) => canScore(model, dataset.task)),
  )
  const chosenDatasets = datasetOptions.filter((dataset) => dataset.ready && datasetIds.includes(dataset.id))
  const tasks = unique(chosenDatasets.map((dataset) => dataset.task))
  const batch = chosenModels.length * chosenDatasets.length > 1
  const scorers = ((spec?.libraries ?? []) as Scorer[]).filter((lib) => tasks.length > 0 && tasks.every((task) => lib.tasks.includes(task)))
  const defaultScorer = tasks.length === 1 ? scorers.find((lib) => lib.default !== false) : undefined
  const scorer = scorers.find((lib) => lib.id === scorerId) ?? defaultScorer
  const judge = scorer?.id === 'judge'
  const model = chosenModels[0]
  const dataset = chosenDatasets[0]
  const endpointAny = modelMode && chosenModels.some(isEndpoint)
  const endpointAll = modelMode && chosenModels.length > 0 && chosenModels.every(isEndpoint)
  const taskPrompts = endpointAll && tasks.length === 1 ? prompts.filter((item) => item.task === tasks[0]) : []
  const prompt = taskPrompts.find((item) => item.id === promptId)
  const askChoice = !batch && modelMode && model && isDecision(model) && dataset && !NATIVE_DECISION_TASKS.has(dataset.task)
  const ready = model ? readiness.byModel[model.id] : undefined
  const notServing = !batch && modelMode && model && ready && !ready.ready ? model : null
  const running = Boolean(job && (!jobState || jobState.status === 'queued' || jobState.status === 'running'))
  const servedName = Object.values(readiness.byModel).find((item) => item.ready && item.row.engine === 'vllm')?.row.served_name

  const blocker = !chosenModels.length
    ? 'Pick a model.'
    : !chosenDatasets.length
      ? 'Pick a dataset.'
      : batch && !modelMode
        ? 'Perfect answers and the simple baseline run on one model and one dataset.'
        : batch && judge
          ? 'The judge Scorer runs one model on one dataset at a time.'
          : null

  function onJobDone(finished: Job) {
    void readiness.refresh()
    if (finished.status !== 'succeeded' || !finished.result) return
    setOutcome(job?.batch
      ? { batch: true, result: finished.result as SweepResult }
      : { batch: false, result: finished.result as PipelineResult })
  }

  /** Only what the user set; the backend fills the rest from each model's own settings. */
  function generationBody(): GenerationParams | undefined {
    const set = definedOnly(generation)
    return endpointAny && Object.keys(set).length ? set : undefined
  }

  const single = chosenModels.length === 1 && isEndpoint(chosenModels[0]) ? chosenModels[0] : undefined
  const singleCard = single ? cards.find((card) => card.id === single.id) : undefined
  const defaults = singleCard?.defaults
  const overrides = Object.keys(definedOnly(generation)).length > 0 || Boolean(systemPrompt.trim()) || Boolean(prompt)
  const effectLabel = single
    ? settingsLabel(mergeGeneration(defaults?.generation, generation), {
      reasoning: single.reasoning,
      promptId: prompt?.id ?? (systemPrompt.trim() ? null : defaults?.prompt_id),
      systemPrompt: prompt ? '' : systemPrompt.trim() ? systemPrompt : defaults?.system_prompt,
    }) || 'server defaults'
    : chosenModels.some(isEndpoint)
      ? `each model's own settings${overrides ? ', with your overrides' : ''}`
      : ''

  function resetOverrides() {
    setGeneration({})
    setSystemPrompt('')
    setPromptId('')
  }

  async function saveAsDefaults() {
    if (!single || !defaults) return
    setError(null)
    setNotice(null)
    const promptPart = prompt
      ? { prompt_id: prompt.id }
      : systemPrompt.trim()
        ? { system_prompt: systemPrompt }
        : { system_prompt: defaults.system_prompt, ...(defaults.prompt_id ? { prompt_id: defaults.prompt_id } : {}) }
    try {
      await updateModelSettings(single.id, { ...promptPart, generation: mergeGeneration(defaults.generation, generation) })
      setCards((await getModelCards()).models)
      resetOverrides()
      setNotice(`Saved as ${single.name} defaults.`)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function onSubmit() {
    setError(null)
    setOutcome(null)
    const promptFields = prompt ? { prompt_id: prompt.id } : {}
    try {
      const started = batch
        ? await startSweep({
          models: chosenModels.map((item) => item.id),
          datasets: chosenDatasets.map((item) => item.id),
          split,
          limit: rows,
          library_id: tasks.length === 1 ? scorer?.id : undefined,
          generation: generationBody(),
          skip_existing: skipExisting,
          ...promptFields,
        })
        : await runPipeline({
          model_id: model.id,
          dataset_id: dataset.id,
          split,
          limit: rows,
          runner: MODES.find((item) => item.id === mode)?.runner,
          library_id: scorer?.id,
          ...(endpointAll ? { generation: generationBody(), ...promptFields } : {}),
          ...(endpointAll && !prompt && systemPrompt.trim() ? { system_prompt: systemPrompt } : {}),
          ...(judge ? { judge_model: judgeModel.trim() || servedName } : {}),
          decision_adapter: askChoice && multipleChoice ? 'reference-choice' : 'auto',
        })
      setJob({ id: started.id, batch })
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Quick run</h1>
          <p>
            Score a model on a dataset with full control over prompt, settings and mode. To rank several models on the same data,
            use <Link to="/benchmark">Benchmarks</Link>.
          </p>
        </div>
      </header>
      <LivePanel />
      {error ? <div className="banner">{error}</div> : null}
      {notice ? <div className="banner ok">{notice}</div> : null}
      <section className="panel run-form">
        <ModelPicker
          models={models}
          chosen={modelIds}
          readiness={readiness.byModel}
          showReady={modelMode}
          onToggle={(id) => setModelIds(toggle(modelIds, id))}
        />
        <DatasetPicker datasets={datasetOptions} chosen={datasetIds} loaded={Boolean(spec)} onToggle={(id) => setDatasetIds(toggle(datasetIds, id))} />
        <div className="form-row">
          <label className="field" title={SPLIT_HINT}>
            Split
            <select value={split} onChange={(event) => setSplit(event.target.value)}>
              {SPLITS.map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
          </label>
          <label className="field">
            Rows
            <select value={rowsParam(rows)} onChange={(event) => {
              // null is a real choice (All rows); only an unparseable value falls back.
              const next = parseRows(event.target.value)
              setRows(next === undefined ? DEFAULT_ROWS : next)
            }}>
              {ROW_OPTIONS.map((item) => <option key={rowsParam(item)} value={rowsParam(item)}>{formatRows(item)}</option>)}
            </select>
          </label>
          <label className="field" title="Perfect answers and the simple baseline show the possible score range without calling a model">
            Mode
            <select value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
              {MODES.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
            </select>
          </label>
          {scorers.length > 1 ? (
            <label className="field">
              Scorer
              <select value={scorer?.id ?? ''} onChange={(event) => setScorerId(event.target.value)}>
                {defaultScorer ? null : <option value="">Default for each task</option>}
                {scorers.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>
          ) : null}
          {taskPrompts.length ? (
            <label className="field">
              Prompt template
              <select value={prompt?.id ?? ''} onChange={(event) => setPromptId(event.target.value)}>
                <option value="">Default</option>
                {taskPrompts.map((item) => <option key={item.id} value={item.id}>{item.id}</option>)}
              </select>
            </label>
          ) : null}
        </div>
        {effectLabel ? (
          <div className="run-effect-actions">
            <p className="run-effect">Settings: <b>{effectLabel}</b></p>
            {overrides ? <button type="button" className="run-link" onClick={resetOverrides}>Reset overrides</button> : null}
            {single && overrides && defaults ? (
              <button type="button" className="run-link" onClick={() => void saveAsDefaults()}>Save as {single.name} defaults</button>
            ) : null}
          </div>
        ) : null}
        {endpointAny || judge || askChoice ? (
          <details className="advanced" open={advancedOpen} onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}>
            <summary>Advanced</summary>
            {judge ? (
              <label className="field">
                Judge model
                <input value={judgeModel} placeholder={servedName ?? 'served model name'} onChange={(event) => setJudgeModel(event.target.value)} />
              </label>
            ) : null}
            {askChoice ? (
              <label className="check" title="Uses answers from the train split as the other choices">
                <input type="checkbox" checked={multipleChoice} onChange={(event) => setMultipleChoice(event.target.checked)} />
                Answer as multiple choice
              </label>
            ) : null}
            {endpointAny ? (
              <GenerationSettingsForm
                value={generation}
                systemPrompt={systemPrompt}
                onChange={setGeneration}
                onSystemPromptChange={setSystemPrompt}
                showSystemPrompt={!batch}
                placeholders={defaults?.generation}
                showThinking={chosenModels.some((item) => item.reasoning)}
                title="Settings overrides"
                promptLabel="Base prompt"
              />
            ) : null}
          </details>
        ) : null}
        {notServing && notServing.engine === 'vllm' ? (
          <div className="banner warn">
            {notServing.name} is not serving. Serve it on <Link to="/models">Models</Link>.
          </div>
        ) : notServing ? (
          <div className="banner warn">{ready?.reason ?? `${notServing.name} is not ready.`}</div>
        ) : null}
        <div className="run-submit">
          {batch ? (
            <label className="check">
              <input type="checkbox" checked={skipExisting} onChange={(event) => setSkipExisting(event.target.checked)} />
              Skip runs that already exist
            </label>
          ) : null}
          <button className="btn solid" type="button" disabled={running || Boolean(blocker || notServing)} onClick={() => void onSubmit()}>
            {batch ? `Run batch of ${chosenModels.length * chosenDatasets.length}` : 'Run'}
          </button>
          {blocker ? <span className="muted">{blocker}</span> : null}
          {batch && endpointAny && !blocker ? <span className="muted">Models are swapped in one at a time.</span> : null}
        </div>
        <JobStatus job={jobState} />
      </section>
      {outcome ? <RunOutcome outcome={outcome} /> : null}
    </>
  )
}
