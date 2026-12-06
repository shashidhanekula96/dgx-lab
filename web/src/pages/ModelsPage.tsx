import { useCallback, useEffect, useState } from 'react'
import {
  deleteModel,
  downloadModelWeights,
  getModelCards,
  getPrompts,
  settingsLabel,
  jobIsActive,
  previewDeleteModel,
  probeModel,
  serveModel,
  CHAT_ENGINES,
  stopServing,
  type Job,
  type ModelCardDetail,
  type PromptTemplate,
} from '../api'
import { ConfirmDelete } from '../components/ConfirmDelete'
import { Drawer } from '../components/Drawer'
import { JobStatus, useJob } from '../components/JobStatus'
import { SortableTable } from '../components/SortableTable'
import { StatusDot } from '../components/StatusDot'
import { useReadiness } from '../hooks/useReadiness'
import { useServing } from '../hooks/useServing'
import { formatGb } from '../lib/format'
import { TERMS, errorMessage } from '../lib/terms'
import type { Tone } from '../lib/tone'
import { ModelForm } from './ModelForm'
import { ModelSettings } from './models/ModelSettings'
import './models.css'

const SERVABLE = new Set(['vllm', 'jev'])
const ENDPOINT = new Set(['ollama', 'openai'])

/** Where a model runs, in one short line plus a detail line. */
function runsOn(model: ModelCardDetail): { label: string; detail: string } {
  if (model.engine === 'ollama') return { label: 'Ollama', detail: model.endpoint?.base_url ?? '' }
  if (model.engine === 'openai') {
    const host = (() => {
      try {
        return new URL(model.endpoint?.base_url ?? '').host
      } catch {
        return model.endpoint?.base_url ?? ''
      }
    })()
    return { label: model.endpoint?.remote ? 'Remote endpoint' : 'Local endpoint', detail: host }
  }
  if (model.engine === 'laya') return { label: 'In-process', detail: 'decision model' }
  if (model.engine === 'jev') return { label: 'vLLM · this GPU', detail: 'decision head' }
  return { label: 'vLLM · this GPU', detail: 'loaded one at a time' }
}

type ProbeState = { modelId: string; text: string; ok: boolean } | null

type TrackedJob = { id: string; modelId: string | null }

function useDeleteModel(onDeleted: () => void, onError: (message: string) => void) {
  const [pending, setPending] = useState<ModelCardDetail | null>(null)
  const [paths, setPaths] = useState<string[]>([])
  const [removeWeights, setRemoveWeights] = useState(true)
  const [removeCatalog, setRemoveCatalog] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!pending) return
    let current = true
    previewDeleteModel(pending.id, { remove_weights: removeWeights, remove_catalog: removeCatalog })
      .then((res) => {
        if (current) setPaths(res.paths)
      })
      .catch((err) => {
        if (current) onError(errorMessage(err))
      })
    return () => {
      current = false
    }
  }, [pending, removeCatalog, removeWeights, onError])

  async function confirm() {
    if (!pending) return
    setBusy(true)
    try {
      await deleteModel(pending.id, { remove_weights: removeWeights, remove_catalog: removeCatalog })
      setPending(null)
      onDeleted()
    } catch (err) {
      onError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  function ask(model: ModelCardDetail) {
    setPaths([])
    setRemoveWeights(true)
    setRemoveCatalog(false)
    setPending(model)
  }

  const dialog = pending ? (
    <ConfirmDelete
      title={`Delete ${pending.name}`}
      paths={paths}
      busy={busy}
      extra={(
        <>
          <label>
            <input type="checkbox" checked={removeWeights} onChange={(event) => setRemoveWeights(event.target.checked)} />
            {' '}Remove downloaded weights
          </label>
          <label>
            <input type="checkbox" checked={removeCatalog} onChange={(event) => setRemoveCatalog(event.target.checked)} />
            {' '}Remove from catalog
          </label>
        </>
      )}
      onCancel={() => setPending(null)}
      onConfirm={() => void confirm()}
    />
  ) : null
  return { ask, dialog }
}

/** The most recent serve, stop or download job. The log appears only when it failed. */
function LatestJob({ job }: { job: Job | null }) {
  if (!job) return null
  return (
    <>
      <JobStatus job={job} showLog={false} />
      {job.status === 'failed' && job.log.length ? (
        <details className="job-failed-log">
          <summary>Show log</summary>
          <pre className="job-log">{job.log.slice(-40).join('\n')}</pre>
        </details>
      ) : null}
    </>
  )
}

export function ModelsPage() {
  const [models, setModels] = useState<ModelCardDetail[]>([])
  const [search, setSearch] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [formOpen, setFormOpen] = useState(false)
  const [editing, setEditing] = useState<ModelCardDetail | null>(null)
  const [tracked, setTracked] = useState<TrackedJob | null>(null)
  const [settingsFor, setSettingsFor] = useState<ModelCardDetail | null>(null)
  const [templates, setTemplates] = useState<PromptTemplate[]>([])
  const [probe, setProbe] = useState<ProbeState>(null)
  const [probing, setProbing] = useState<string | null>(null)
  const { serving, servedModel, busy, refresh: refreshServing } = useServing()
  const { byModel, refresh: refreshReadiness } = useReadiness()

  const reload = useCallback(() => {
    getModelCards()
      .then((res) => setModels(res.models))
      .catch((err) => setError(errorMessage(err)))
  }, [])
  useEffect(reload, [reload])
  useEffect(() => {
    getPrompts().then((res) => setTemplates(res.prompts)).catch(() => setTemplates([]))
  }, [])

  const trackedJob = useJob(tracked?.id ?? null, () => {
    reload()
    refreshServing()
    refreshReadiness()
  })
  // A serve job started elsewhere still shows up here while it runs.
  const job = trackedJob ?? (jobIsActive(serving?.job) ? serving?.job ?? null : null)
  const downloadingId = tracked && jobIsActive(trackedJob) ? tracked.modelId : null
  const remove = useDeleteModel(reload, setError)

  async function start(action: () => Promise<Job>, modelId: string | null) {
    setError(null)
    try {
      const next = await action()
      setTracked({ id: next.id, modelId })
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  async function testConnection(model: ModelCardDetail) {
    setProbing(model.id)
    setProbe(null)
    try {
      const result = await probeModel(model.id)
      setProbe({
        modelId: model.id,
        ok: result.ok,
        text: result.ok
          ? `${model.name}: answered “${result.reply || '…'}” in ${Math.round(result.latency_ms ?? 0)} ms from ${result.base_url}`
          : `${model.name}: ${result.error ?? 'no answer'}`,
      })
      refreshReadiness()
    } catch (err) {
      setProbe({ modelId: model.id, ok: false, text: `${model.name}: ${errorMessage(err)}` })
    } finally {
      setProbing(null)
    }
  }

  const nameOf = (id: string | null | undefined) => models.find((model) => model.id === id)?.name ?? id ?? ''

  function statusOf(model: ModelCardDetail): { tone: Tone; label: string; title?: string } {
    const ready = byModel[model.id]
    if (downloadingId === model.id) return { tone: 'info', label: model.engine === 'ollama' ? 'Pulling' : 'Downloading' }
    if (model.engine === 'ollama') {
      if (model.endpoint?.server_up === false) return { tone: 'fail', label: 'Ollama not running', title: 'Start it with `ollama serve`' }
      if (!model.installed) return { tone: 'warn', label: 'Not pulled', title: 'Pull it into Ollama first' }
      return ready?.ready ? { tone: 'ok', label: 'Ready' } : { tone: 'warn', label: 'Not ready', title: ready?.reason ?? undefined }
    }
    if (model.engine === 'openai') {
      if (model.endpoint?.key_set === false) return { tone: 'fail', label: 'Key missing', title: `Set ${model.endpoint.api_key_env} where you start the lab` }
      return ready?.ready ? { tone: 'ok', label: 'Reachable' } : { tone: 'warn', label: 'Unreachable', title: ready?.reason ?? undefined }
    }
    if (!model.installed) return { tone: 'fail', label: 'Weights missing', title: 'Download the weights first' }
    if (servedModel === model.id) return { tone: 'ok', label: 'Serving' }
    if (ready?.ready) return { tone: 'ok', label: 'Ready' }
    return { tone: 'warn', label: 'Not served', title: ready?.reason ?? undefined }
  }

  const settingsOf = (model: ModelCardDetail) =>
    model.defaults
      ? settingsLabel(model.defaults.generation, {
        reasoning: model.reasoning,
        systemPrompt: model.defaults.system_prompt,
        promptId: model.defaults.prompt_id,
      })
      : ''

  const servingText = busy
    ? `Switching to ${nameOf(serving?.model_id)}…`
    : servedModel
      ? `Serving ${nameOf(servedModel)}${serving?.load_s != null ? ` · loaded in ${Math.round(serving.load_s)} s` : ''}`
      : 'Nothing serving'

  function openForm(model: ModelCardDetail | null) {
    setEditing(model)
    setFormOpen(true)
  }

  return (
    <>
      <header className="page-head">
        <h1>Models</h1>
        <div className="models-head-actions">
          <span className={`pill ${busy ? 'info' : servedModel ? 'ok' : ''}`}>{servingText}</span>
          {servedModel ? (
            <button className="btn" type="button" disabled={busy} onClick={() => void start(stopServing, null)}>Stop</button>
          ) : null}
          <button className="btn solid" type="button" onClick={() => openForm(null)}>Add model</button>
        </div>
      </header>
      <p className="muted page-lede">
        Add models three ways: download from Hugging Face and serve them with vLLM on this GPU, pull them into Ollama, or connect any
        OpenAI-compatible endpoint (LM Studio, llama.cpp, a cloud vLLM, OpenAI, OpenRouter). Ollama and endpoint models need no loading,
        so benchmarks run them back to back.
      </p>
      {error ? <div className="banner">{error}</div> : null}
      {probe ? <div className={`banner ${probe.ok ? 'ok' : ''}`} role="status">{probe.text}</div> : null}
      <LatestJob job={job} />
      <SortableTable<ModelCardDetail>
        rows={models}
        rowKey={(model) => model.id}
        searchText={search}
        onSearchText={setSearch}
        empty={<p className="muted">No models yet.</p>}
        columns={[
          {
            key: 'name',
            label: TERMS.model,
            sortValue: (model) => `${model.name} ${model.repo} ${model.id}`,
            render: (model) => (
              <>
                {model.name}
                <div className="muted">{ENDPOINT.has(model.engine) ? model.endpoint?.model : model.repo}</div>
              </>
            ),
          },
          {
            key: 'runs',
            label: 'Runs on',
            sortValue: (model) => runsOn(model).label,
            render: (model) => {
              const where = runsOn(model)
              return (
                <span className="model-runs-on">
                  {where.label}
                  {where.detail ? <span className="muted">{where.detail}</span> : null}
                </span>
              )
            },
          },
          {
            key: 'size',
            label: 'Size',
            sortValue: (model) => model.size_gb,
            render: (model) => (
              <>
                {ENDPOINT.has(model.engine) ? '—' : formatGb(model.size_gb)}
                {model.params_b ? <div className="muted">{model.params_b}B params</div> : null}
              </>
            ),
          },
          {
            key: 'status',
            label: 'Status',
            sortValue: (model) => statusOf(model).label,
            render: (model) => <StatusDot {...statusOf(model)} />,
          },
          {
            key: 'settings',
            label: 'Settings',
            sortValue: (model) => settingsOf(model),
            render: (model) => <span className="models-settings-cell muted">{settingsOf(model) || '—'}</span>,
          },
          {
            key: 'actions',
            label: '',
            render: (model) => {
              const servable = SERVABLE.has(model.engine) && model.attachable
              return (
                <div className="model-actions">
                  {!model.installed && (model.engine === 'ollama' || (model.repo && !ENDPOINT.has(model.engine))) ? (
                    <button
                      className="btn"
                      type="button"
                      disabled={downloadingId === model.id || (model.engine === 'ollama' && model.endpoint?.server_up === false)}
                      onClick={() => void start(() => downloadModelWeights(model.id), model.id)}
                    >
                      {model.engine === 'ollama' ? 'Pull' : 'Download'}
                    </button>
                  ) : null}
                  {ENDPOINT.has(model.engine) && model.installed ? (
                    <button className="btn" type="button" disabled={probing === model.id} onClick={() => void testConnection(model)}>
                      {probing === model.id ? 'Testing…' : 'Test connection'}
                    </button>
                  ) : null}
                  {model.engine === 'laya' ? <span className="muted">Runs in-process</span> : null}
                  {servable && model.installed && servedModel !== model.id ? (
                    <button className="btn" type="button" disabled={busy} onClick={() => void start(() => serveModel(model.id), null)}>
                      Serve
                    </button>
                  ) : null}
                  {CHAT_ENGINES.has(model.engine) ? <button className="btn" type="button" onClick={() => setSettingsFor(model)}>Settings</button> : null}
                  {servable || ENDPOINT.has(model.engine) ? <button className="btn" type="button" onClick={() => openForm(model)}>Edit</button> : null}
                  <button className="btn danger" type="button" onClick={() => remove.ask(model)}>Delete</button>
                </div>
              )
            },
          },
        ]}
      />
      <Drawer title={editing ? `Edit ${editing.name}` : 'Add model'} open={formOpen} onClose={() => setFormOpen(false)}>
        <ModelForm
          key={editing?.id ?? 'new'}
          editing={editing}
          onSaved={() => {
            setFormOpen(false)
            reload()
            refreshReadiness()
          }}
        />
      </Drawer>
      <Drawer title={settingsFor ? `Settings: ${settingsFor.name}` : 'Settings'} open={settingsFor !== null} onClose={() => setSettingsFor(null)}>
        {settingsFor ? (
          <ModelSettings
            key={settingsFor.id}
            model={settingsFor}
            templates={templates}
            onSaved={() => {
              setSettingsFor(null)
              reload()
            }}
          />
        ) : null}
      </Drawer>
      {remove.dialog}
    </>
  )
}
