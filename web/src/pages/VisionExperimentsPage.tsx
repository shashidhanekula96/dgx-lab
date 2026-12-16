import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { createVisionExperiment, getModelCards, getVisionExperiments, getVisionSmokeJob, getVisionSmokeStatus, getJob, cancelVisionExperiment, getLibraries, type Job, type ModelCardDetail, type VisionExperiment } from '../api'
import { usePoll } from '../hooks/usePoll'
import { errorMessage } from '../lib/terms'
import './vision.css'

const TASKS = ['categorize', 'route', 'extract', 'summarize', 'probability', 'instruct', 'toolcall', 'decide']

export function VisionExperimentsPage() {
  const [models, setModels] = useState<ModelCardDetail[]>([])
  const [libraries, setLibraries] = useState<Array<{ id: string; name: string; tasks: string[]; scorer_id: string }>>([])
  const [kind, setKind] = useState<'local' | 'huggingface'>('local')
  const [name, setName] = useState('Image to state experiment')
  const [localPath, setLocalPath] = useState('')
  const [manifest, setManifest] = useState('')
  const [hfDataset, setHfDataset] = useState('')
  const [hfConfig, setHfConfig] = useState('')
  const [hfImageField, setHfImageField] = useState('image')
  const [hfReferenceField, setHfReferenceField] = useState('label')
  const [hfTrainSplit, setHfTrainSplit] = useState('train')
  const [hfTestSplit, setHfTestSplit] = useState('test')
  const [hfGoldSplit, setHfGoldSplit] = useState('validation')
  const [visionModel, setVisionModel] = useState('')
  const [smokeImage, setSmokeImage] = useState('')
  const [visionPrompt, setVisionPrompt] = useState('Inspect the image and return a JSON object describing the observable state. Do not infer facts that are not visible.')
  const [downstreamPrompt, setDownstreamPrompt] = useState('Use this visual state to answer the task:\n{state}')
  const [stateSchema, setStateSchema] = useState('')
  const [tasks, setTasks] = useState<string[]>(['categorize'])
  const [downstreamModels, setDownstreamModels] = useState<string[]>([])
  const [evalSplit, setEvalSplit] = useState<'gold' | 'test'>('gold')
  const [limit, setLimit] = useState('')
  const [libraryId, setLibraryId] = useState('')
  const [judgeModel, setJudgeModel] = useState('')
  const [smokeJob, setSmokeJob] = useState<Job | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const experiments = usePoll(getVisionExperiments, 3000)
  const smoke = usePoll(() => visionModel ? getVisionSmokeStatus(visionModel) : Promise.resolve(null), 3000)
  const job = usePoll(() => smokeJob ? getJob(smokeJob.id) : Promise.resolve(null), 1500)
  const visionModels = useMemo(() => models.filter((model) => model.modality === 'vision'), [models])
  const downstreamChoices = useMemo(() => models.filter((model) => model.modality !== 'vision' && model.installed && model.attachable), [models])
  const currentSmokeJob = job.data ?? smokeJob

  useEffect(() => {
    Promise.all([getModelCards(), getLibraries()]).then(([modelResult, libraryResult]) => {
      setModels(modelResult.models)
      setLibraries(libraryResult.libraries)
      const initialVision = modelResult.models.find((model) => model.modality === 'vision')
      if (initialVision) setVisionModel(initialVision.id)
      const installed = modelResult.models.find((model) => model.modality !== 'vision' && model.installed && model.attachable)
      if (installed) setDownstreamModels([installed.id])
    }).catch((err) => setError(errorMessage(err)))
  }, [])

  async function runSmoke() {
    setError('')
    try {
      setSmokeJob(await getVisionSmokeJob({ model_id: visionModel, image_path: smokeImage }))
      await smoke.refresh()
    } catch (err) { setError(errorMessage(err)) }
  }

  async function create() {
    setBusy(true)
    setError('')
    try {
      let schema: Record<string, unknown> | undefined
      if (stateSchema.trim()) {
        try { schema = JSON.parse(stateSchema) } catch { throw new Error('The state schema is not valid JSON') }
      }
      const source = kind === 'local'
        ? { kind, path: localPath, ...(manifest ? { manifest } : {}), license: 'local' }
        : { kind, dataset: hfDataset, ...(hfConfig ? { config: hfConfig } : {}), image_field: hfImageField,
            ...(hfReferenceField ? { reference_field: hfReferenceField } : {}),
            splits: { train: hfTrainSplit, test: hfTestSplit, gold: hfGoldSplit } }
      await createVisionExperiment({
        name, source, vision_model_id: visionModel, vision_prompt: visionPrompt, downstream_prompt: downstreamPrompt,
        ...(schema ? { state_schema: schema } : {}),
        tasks, models: downstreamModels, eval_split: evalSplit,
        ...(limit ? { limit: Number(limit) } : {}), seed: 1,
        ...(libraryId ? { library_id: libraryId } : {}), ...(judgeModel ? { judge_model: judgeModel } : {}),
      })
      await experiments.refresh()
    } catch (err) { setError(errorMessage(err)) } finally { setBusy(false) }
  }

  const state = smoke.data?.status ?? 'checking'
  return (
    <section className="vision-page">
      <Link className="back-link" to="/benchmark">← Benchmarks</Link>
      <header><h1>Vision experiments</h1><p>Turn images into versioned structured states, then evaluate selected text models on those states.</p><p className="muted">Install image-source support with <code>uv sync --extra vision</code>. The first source from Hugging Face may download dataset metadata/images through datasets; generated image content is sent only to the loopback vLLM endpoint.</p></header>
      {error ? <div className="notice error">{error}</div> : null}
      <div className="card">
        <h2>1. Verify the vision serving runtime</h2>
        <p>Download a vision model (a card with <code>modality: vision</code>) from Models, then run a multimodal smoke test against the pinned vLLM image. The sample must be inside the local DGX Lab data root.</p>
        <div className="form-grid">
          <label className="field">Vision model<select value={visionModel} onChange={(e) => setVisionModel(e.target.value)}>{visionModels.map((model) => <option key={model.id} value={model.id}>{model.name} · {model.status}</option>)}</select></label>
          <label className="field">Local smoke image path<input value={smokeImage} onChange={(e) => setSmokeImage(e.target.value)} placeholder="~/dgx-lab/images/sample.jpg" /></label>
        </div>
        <div className="row-actions"><button className="btn" disabled={!visionModel || !smokeImage || (currentSmokeJob ? ['queued', 'running'].includes(currentSmokeJob.status) : false)} onClick={() => void runSmoke()}>Run multimodal smoke test</button><span>Smoke status: <strong>{state}</strong>{smoke.data?.tested_at ? ` · ${new Date(smoke.data.tested_at).toLocaleString()}` : ''}</span></div>
        {currentSmokeJob ? <p className="muted">{currentSmokeJob.status}: {currentSmokeJob.progress?.message || currentSmokeJob.error || ''}</p> : null}
      </div>

      <div className="card">
        <h2>2. Configure compound experiment</h2>
        <div className="form-grid">
          <label className="field">Experiment name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
          <label className="field">Image source<select value={kind} onChange={(e) => setKind(e.target.value as 'local' | 'huggingface')}><option value="local">Local folder</option><option value="huggingface">Hugging Face dataset</option></select></label>
          {kind === 'local' ? <>
            <label className="field">Image folder<input value={localPath} onChange={(e) => setLocalPath(e.target.value)} placeholder="~/dgx-lab/images/my-set" /></label>
            <label className="field">Manifest path (optional)<input value={manifest} onChange={(e) => setManifest(e.target.value)} placeholder="manifest.jsonl or images.csv" /></label>
          </> : <>
            <label className="field">Dataset id<input value={hfDataset} onChange={(e) => setHfDataset(e.target.value)} placeholder="organization/dataset" /></label>
            <label className="field">Dataset config (optional)<input value={hfConfig} onChange={(e) => setHfConfig(e.target.value)} /></label>
            <label className="field">Image column<input value={hfImageField} onChange={(e) => setHfImageField(e.target.value)} /></label>
            <label className="field">Reference column (optional)<input value={hfReferenceField} onChange={(e) => setHfReferenceField(e.target.value)} /></label>
            <label className="field">Train split<input value={hfTrainSplit} onChange={(e) => setHfTrainSplit(e.target.value)} /></label>
            <label className="field">Test split<input value={hfTestSplit} onChange={(e) => setHfTestSplit(e.target.value)} /></label>
            <label className="field">Gold split<input value={hfGoldSplit} onChange={(e) => setHfGoldSplit(e.target.value)} /></label>
          </>}
          <label className="field">Evaluation split<select value={evalSplit} onChange={(e) => setEvalSplit(e.target.value as 'gold' | 'test')}><option value="gold">Gold</option><option value="test">Test</option></select></label>
          <label className="field">Max rows per split (blank = all)<input type="number" min="1" value={limit} onChange={(e) => setLimit(e.target.value)} /></label>
        </div>
        {kind === 'huggingface' ? <p className="muted">Private datasets use HF_TOKEN. Local images from this source are never uploaded to Hugging Face.</p> : <p className="muted">A manifest can contain image, split, and reference columns. Without references, records are prediction-only.</p>}
        <label className="field">Vision prompt<textarea rows={3} value={visionPrompt} onChange={(e) => setVisionPrompt(e.target.value)} /></label>
        <label className="field">State schema (optional JSON Schema; blank = any JSON object)<textarea rows={3} value={stateSchema} onChange={(e) => setStateSchema(e.target.value)} placeholder={'{"type": "object", "properties": {"leaf_color": {"type": "string"}, "spots": {"type": "boolean"}}, "required": ["leaf_color", "spots"]}'} /></label>
        <label className="field">Downstream prompt (use {'{state}'} for generated state)<textarea rows={3} value={downstreamPrompt} onChange={(e) => setDownstreamPrompt(e.target.value)} /></label>
        <h3>Tasks</h3>
        <div className="selection-grid">{TASKS.map((task) => <label key={task}><input type="checkbox" checked={tasks.includes(task)} onChange={(e) => setTasks(e.target.checked ? [...tasks, task] : tasks.filter((item) => item !== task))} /> {task}</label>)}</div>
        <h3>Downstream models</h3>
        <div className="selection-grid">{downstreamChoices.map((model) => <label key={model.id}><input type="checkbox" checked={downstreamModels.includes(model.id)} onChange={(e) => setDownstreamModels(e.target.checked ? [...downstreamModels, model.id] : downstreamModels.filter((id) => id !== model.id))} /> {model.name} <span className="muted">({model.tasks.filter((task) => tasks.includes(task)).join(', ') || 'no selected task supported'})</span></label>)}</div>
        <div className="form-grid">
          <label className="field">Scoring library (optional)<select value={libraryId} onChange={(e) => setLibraryId(e.target.value)}><option value="">Task default</option>{libraries.map((library) => <option key={library.id} value={library.id}>{library.name} · {library.scorer_id}</option>)}</select></label>
          <label className="field">Judge model (optional)<select value={judgeModel} onChange={(e) => setJudgeModel(e.target.value)}><option value="">Use downstream model</option>{models.filter((model) => model.installed && model.modality !== 'vision' && model.attachable).map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}</select><span className="muted">The existing single-model server must serve the downstream endpoint model to judge itself. Separate judge models work with in-process decision models.</span></label>
        </div>
        <button className="btn primary" disabled={busy || !name || !visionModel || !downstreamModels.length || !tasks.length || state !== 'passed'} onClick={() => void create()}>Create experiment</button>
        {state === 'stale' ? <span className="muted"> The model revision or vLLM image changed since the smoke test passed. Run it again.</span>
          : state !== 'passed' ? <span className="muted"> Pass the smoke test before launching compound inference.</span> : null}
      </div>

      <div className="card">
        <h2>Experiments and linked runs</h2>
        {!experiments.data?.length ? <p className="muted">No compound experiments yet.</p> : <div className="experiment-list">{experiments.data.map((experiment: VisionExperiment) => <ExperimentRow key={experiment.id} experiment={experiment} onCancel={async () => { await cancelVisionExperiment(experiment.id); await experiments.refresh() }} />)}</div>}
      </div>
    </section>
  )
}

function ExperimentRow({ experiment, onCancel }: { experiment: VisionExperiment; onCancel: () => Promise<void> }) {
  const states = experiment.row_status
  return <article className="experiment-row"><div><strong>{experiment.name}</strong><span>{experiment.id} · {experiment.status} · {experiment.progress?.phase || 'queued'}</span></div>
    {states ? <span>Images: {Object.entries(states).map(([split, counts]) => `${split} ${counts.succeeded ?? 0}/${Object.values(counts).reduce((a, b) => a + b, 0)} usable`).join(' · ')}</span> : null}
    {experiment.warnings?.map((warning) => <p key={warning} className="warning">{warning}</p>)}
    <div className="row-actions">{experiment.dataset_ids?.map((id) => <a key={id} href={`/datasets?dataset=${encodeURIComponent(id)}`}>{id}</a>)}{experiment.runs?.map((run, index) => <span key={index}>{run.model_id}/{run.task}: {run.run_id ? <a href={`/runs/${encodeURIComponent(run.run_id)}`}>{run.run_id}</a> : run.status}{run.status === 'failed_kpi' ? ' (KPI gate failed)' : ''}</span>)}{['queued', 'running'].includes(experiment.status) ? <button className="btn" onClick={() => void onCancel()}>Cancel</button> : null}</div>
    {experiment.error ? <p className="error">{experiment.error}</p> : null}
  </article>
}
