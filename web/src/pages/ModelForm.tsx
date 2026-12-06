import { useState, type FormEvent } from 'react'
import { DATASET_TASKS, createModelCard, updateModelCard, type ModelCardDetail, type ModelCardInput } from '../api'
import { errorMessage } from '../lib/terms'

const DTYPES = ['bfloat16', 'float16', 'float32', 'fp8', 'auto']

/** Where the model runs. Each source shows only the fields it needs. */
type Source = 'vllm' | 'ollama' | 'openai'

const SOURCES: Array<{ id: Source; title: string; text: string }> = [
  { id: 'vllm', title: 'Hugging Face → vLLM', text: 'Download weights and serve them on this machine’s NVIDIA GPU. Best for exact, repeatable numbers.' },
  { id: 'ollama', title: 'Ollama', text: 'Pull a model into Ollama. Works on Linux, macOS and CPU-only machines; no Docker needed.' },
  { id: 'openai', title: 'OpenAI-compatible endpoint', text: 'Any server with /v1/chat/completions: LM Studio, llama.cpp, vLLM on a cloud cluster, OpenAI, OpenRouter.' },
]

type CardForm = {
  source: Source
  id: string
  name: string
  repo: string
  served_name: string
  dtype: string
  params_b: string
  reasoning: boolean
  tasks: string[]
  license: string
  max_model_len: string
  gpu_memory_utilization: string
  extra_args: string
  // Ollama / endpoint
  model: string
  base_url: string
  api_key_env: string
  remote: boolean
  insecure_http: boolean
  server: 'openai' | 'vllm' | 'other'
}

const EMPTY_FORM: CardForm = {
  source: 'vllm',
  id: '',
  name: '',
  repo: '',
  served_name: '',
  dtype: 'bfloat16',
  params_b: '',
  reasoning: false,
  tasks: ['categorize'],
  license: '',
  max_model_len: '8192',
  gpu_memory_utilization: '0.75',
  extra_args: '',
  model: '',
  base_url: '',
  api_key_env: '',
  remote: false,
  insecure_http: false,
  server: 'openai',
}

function formFromCard(card: ModelCardDetail): CardForm {
  const ep = card.endpoint
  return {
    ...EMPTY_FORM,
    source: card.engine === 'ollama' || card.engine === 'openai' ? card.engine : 'vllm',
    id: card.id,
    name: card.name,
    repo: card.repo ?? '',
    served_name: card.served_name ?? '',
    dtype: card.dtype || 'bfloat16',
    params_b: card.params_b == null ? '' : String(card.params_b),
    reasoning: Boolean(card.reasoning),
    tasks: card.tasks ?? [],
    license: card.license ?? '',
    max_model_len: String(card.serve?.max_model_len ?? (card.engine === 'jev' ? 4096 : 8192)),
    gpu_memory_utilization: String(card.serve?.gpu_memory_utilization ?? 0.75),
    extra_args: (card.serve?.extra_args ?? []).join(' '),
    model: ep?.model ?? '',
    base_url: card.engine === 'openai' ? ep?.base_url ?? '' : '',
    api_key_env: ep?.api_key_env ?? '',
    remote: Boolean(ep?.allow_remote),
    insecure_http: Boolean(ep?.insecure_http),
    server: ep?.server ?? 'openai',
  }
}

/** A suggested id: "Qwen/Qwen3-8B" -> "qwen3-8b", "qwen3:8b" -> "qwen3-8b". */
function slug(text: string) {
  const name = text.split('/').pop() ?? ''
  return name.toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64)
}

/** The text the id is suggested from, per source. */
const idSource = (form: CardForm) => (form.source === 'vllm' ? form.repo : form.model)

const isLoopback = (url: string) => /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:|\/|$)/i.test(url.trim())

function cardInput(form: CardForm, editing: ModelCardDetail | null): ModelCardInput {
  const common: ModelCardInput = {
    id: form.id.trim(),
    name: form.name.trim(),
    repo: form.repo.trim() || undefined,
    // Keep fields this form does not edit.
    family: editing?.family || undefined,
    alignment: editing?.alignment || undefined,
    notes: editing?.notes || undefined,
    engine: form.source === 'vllm' ? editing?.engine ?? 'vllm' : form.source,
    params_b: form.params_b.trim() ? Number(form.params_b) : undefined,
    reasoning: form.reasoning,
    tasks: form.tasks,
    license: form.license.trim() || undefined,
  }
  if (form.source === 'ollama') {
    return { ...common, served_name: form.model.trim(), endpoint: { model: form.model.trim() } }
  }
  if (form.source === 'openai') {
    const remote = !isLoopback(form.base_url)
    return {
      ...common,
      served_name: form.model.trim(),
      endpoint: {
        base_url: form.base_url.trim(),
        model: form.model.trim(),
        api_key_env: form.api_key_env.trim() || undefined,
        allow_remote: remote ? form.remote : undefined,
        insecure_http: remote && form.base_url.trim().startsWith('http://') ? form.insecure_http : undefined,
        server: form.server,
      },
    }
  }
  return {
    ...common,
    served_name: form.served_name.trim() || undefined,
    local_dir: editing ? editing.local_dir.split('/').pop() : undefined,
    dtype: form.dtype,
    revision: editing?.revision_pin || undefined,
    serve: {
      max_model_len: Number(form.max_model_len),
      gpu_memory_utilization: Number(form.gpu_memory_utilization),
      extra_args: form.extra_args.split(/\s+/).filter(Boolean),
    },
  }
}

/** Add or edit one model card: pick where it runs, then the fields for that source. */
export function ModelForm({ editing, onSaved }: { editing: ModelCardDetail | null; onSaved: () => void }) {
  const [form, setForm] = useState<CardForm>(editing ? formFromCard(editing) : EMPTY_FORM)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const set = <K extends keyof CardForm>(key: K, value: CardForm[K]) => setForm((prev) => ({ ...prev, [key]: value }))
  /** Update the text the id comes from, and keep the id suggestion in step until the user edits it. */
  const setIdSource = (key: 'repo' | 'model', value: string) =>
    setForm((prev) => {
      const next = { ...prev, [key]: value }
      const suggested = editing || (prev.id && prev.id !== slug(idSource(prev))) ? prev.id : slug(idSource(next))
      const prefix = next.source === 'ollama' && suggested && !suggested.startsWith('ollama-') ? 'ollama-' : ''
      return { ...next, id: editing ? prev.id : (prefix + suggested).slice(0, 64) }
    })

  const remote = form.source === 'openai' && form.base_url.trim() !== '' && !isLoopback(form.base_url)

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    setSaving(true)
    setError(null)
    try {
      const body = cardInput(form, editing)
      if (editing) await updateModelCard(editing.id, body)
      else await createModelCard(body)
      onSaved()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <form className="model-form" onSubmit={(event) => void onSubmit(event)}>
      {error ? <div className="banner">{error}</div> : null}
      <fieldset className="model-sources" disabled={Boolean(editing)}>
        <legend>Where does this model run?</legend>
        {SOURCES.map((source) => (
          <label key={source.id} className={`model-source ${form.source === source.id ? 'on' : ''}`}>
            <input type="radio" name="source" checked={form.source === source.id} onChange={() => set('source', source.id)} />
            <strong>{source.title}</strong>
            <span className="muted">{source.text}</span>
          </label>
        ))}
      </fieldset>

      {form.source === 'vllm' ? (
        <label className="field">
          <span>Hugging Face repo</span>
          <input required placeholder="Qwen/Qwen3-8B" value={form.repo} onChange={(event) => setIdSource('repo', event.target.value)} />
        </label>
      ) : null}

      {form.source === 'ollama' ? (
        <label className="field">
          <span>Ollama model</span>
          <input required placeholder="qwen3:8b" value={form.model} onChange={(event) => setIdSource('model', event.target.value)} />
          <small className="muted">A name from ollama.com/library, with its tag. Download pulls it into your local Ollama.</small>
        </label>
      ) : null}

      {form.source === 'openai' ? (
        <>
          <div className="form-row">
            <label className="field">
              <span>Base URL</span>
              <input required type="url" placeholder="http://127.0.0.1:1234" value={form.base_url} onChange={(event) => set('base_url', event.target.value)} />
            </label>
            <label className="field">
              <span>Model name on that server</span>
              <input required placeholder="qwen/qwen3-8b" value={form.model} onChange={(event) => setIdSource('model', event.target.value)} />
            </label>
          </div>
          <div className="form-row">
            <label className="field">
              <span>API key variable (optional)</span>
              <input
                placeholder="OPENROUTER_API_KEY"
                pattern="[A-Z_][A-Z0-9_]{0,63}"
                value={form.api_key_env}
                onChange={(event) => set('api_key_env', event.target.value.toUpperCase())}
              />
              <small className="muted">The name of an environment variable, not the key. Set it where you start the lab; the key is never saved.</small>
            </label>
            <label className="field">
              <span>Server type</span>
              <select value={form.server} onChange={(event) => set('server', event.target.value as CardForm['server'])}>
                <option value="openai">OpenAI-style API (OpenAI, OpenRouter, LM Studio…)</option>
                <option value="vllm">vLLM (accepts thinking on/off)</option>
                <option value="other">Other</option>
              </select>
            </label>
          </div>
          {remote ? (
            <div className="banner warn model-remote">
              <label>
                <input type="checkbox" checked={form.remote} onChange={(event) => set('remote', event.target.checked)} />
                {' '}This server is not on this machine. Allow the lab to send prompts and dataset rows to it.
              </label>
              {form.base_url.trim().startsWith('http://') ? (
                <label>
                  <input type="checkbox" checked={form.insecure_http} onChange={(event) => set('insecure_http', event.target.checked)} />
                  {' '}Allow plain http (only for a private cluster or an SSH tunnel)
                </label>
              ) : null}
            </div>
          ) : null}
        </>
      ) : null}

      <div className="form-row">
        <label className="field">
          <span>Name</span>
          <input required value={form.name} onChange={(event) => set('name', event.target.value)} />
        </label>
        <label className="field">
          <span>Id</span>
          <input
            required
            pattern="[a-z0-9][a-z0-9_\-]{0,63}"
            disabled={Boolean(editing)}
            value={form.id}
            onChange={(event) => set('id', event.target.value)}
          />
        </label>
        {form.source === 'vllm' ? (
          <label className="field">
            <span>Served name</span>
            <input placeholder={form.id || 'same as id'} value={form.served_name} onChange={(event) => set('served_name', event.target.value)} />
          </label>
        ) : (
          <label className="field">
            <span>Hugging Face repo (optional)</span>
            <input placeholder="Qwen/Qwen3-8B" value={form.repo} onChange={(event) => set('repo', event.target.value)} />
          </label>
        )}
      </div>
      <div className="form-row">
        {form.source === 'vllm' ? (
          <label className="field">
            <span>dtype</span>
            <select value={form.dtype} onChange={(event) => set('dtype', event.target.value)}>
              {DTYPES.map((dtype) => <option key={dtype}>{dtype}</option>)}
            </select>
          </label>
        ) : null}
        <label className="field">
          <span>Params (B)</span>
          <input type="number" min="0" step="0.1" value={form.params_b} onChange={(event) => set('params_b', event.target.value)} />
        </label>
        <label className="model-form-check">
          <input type="checkbox" checked={form.reasoning} onChange={(event) => set('reasoning', event.target.checked)} />
          {' '}Reasoning model
        </label>
      </div>
      <fieldset className="model-form-tasks">
        <legend>Tasks it is meant for (leave all off to allow every task)</legend>
        {DATASET_TASKS.map((task) => (
          <label key={task}>
            <input
              type="checkbox"
              checked={form.tasks.includes(task)}
              onChange={(event) =>
                set('tasks', event.target.checked ? [...form.tasks, task] : form.tasks.filter((item) => item !== task))
              }
            />
            {' '}{task}
          </label>
        ))}
      </fieldset>
      {form.source === 'vllm' ? (
        <details className="advanced">
          <summary>Serve settings</summary>
          <div className="form-row">
            <label className="field">
              <span>Max context</span>
              <input type="number" min="256" max="262144" step="256" value={form.max_model_len} onChange={(event) => set('max_model_len', event.target.value)} />
            </label>
            <label className="field">
              <span>GPU memory share</span>
              <input type="number" min="0.1" max="0.95" step="0.05" value={form.gpu_memory_utilization} onChange={(event) => set('gpu_memory_utilization', event.target.value)} />
            </label>
            <label className="field">
              <span>Extra vLLM flags</span>
              <input
                placeholder="--enable-prefix-caching"
                disabled={editing?.engine === 'jev'}
                value={form.extra_args}
                onChange={(event) => set('extra_args', event.target.value)}
              />
            </label>
          </div>
        </details>
      ) : null}
      <div className="form-row">
        <button className="btn solid" type="submit" disabled={saving || (remote && !form.remote)}>
          {editing ? 'Save changes' : 'Add model'}
        </button>
      </div>
    </form>
  )
}
