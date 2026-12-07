import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getDatasets, getEvalSuites, getMonitor, type Monitor, type RunMeta } from '../api'
import { SortableTable } from '../components/SortableTable'
import { useReadiness } from '../hooks/useReadiness'
import { useServing } from '../hooks/useServing'
import { formatGb } from '../lib/format'
import { errorMessage } from '../lib/terms'
import { runColumns } from './runColumns'
import './overview.css'

/** Which ways of running models this machine supports. Endpoints always work; vLLM needs an NVIDIA GPU and Docker. */
function Backends({ host }: { host: Monitor['host'] }) {
  const ollama = host.checks.find((check) => check.name === 'ollama')
  return (
    <div className="backends">
      <span className={`pill ${host.ok ? 'ok' : ''}`} title={host.ok ? 'NVIDIA GPU, CUDA and Docker found' : host.summary}>
        vLLM on this GPU: {host.ok ? 'available' : 'not available'}
      </span>
      <span className={`pill ${ollama?.ok ? 'ok' : ''}`} title={ollama?.detail}>Ollama: {ollama?.ok ? 'running' : 'not running'}</span>
      <span className="pill ok" title="LM Studio, llama.cpp, cloud vLLM, OpenAI, OpenRouter">OpenAI-compatible endpoints: available</span>
      <details className="advanced">
        <summary>Machine details</summary>
        <ul>
          {host.checks.map((check) => (
            <li key={check.name}>{check.ok ? '✓' : '–'} {check.name.replaceAll('_', ' ')}: {check.detail}</li>
          ))}
        </ul>
      </details>
    </div>
  )
}

type Step = { title: string; done: boolean; text: string; to: string; action: string }

/** The four steps from a fresh clone to a ranked leaderboard, ticked off from live state. */
function GetStarted({ steps }: { steps: Step[] }) {
  const next = steps.findIndex((step) => !step.done)
  const all = next === -1
  return (
    <details className="section get-started" open={!all}>
      <summary>
        <h2>Get started</h2>
        <span className="muted">{all ? 'All set' : `${steps.filter((step) => step.done).length} of ${steps.length} done`}</span>
      </summary>
      <ol>
        {steps.map((step, index) => (
          <li key={step.title} className={step.done ? 'done' : index === next ? 'next' : ''}>
            <b aria-hidden="true">{step.done ? '✓' : index + 1}</b>
            <div>
              <strong>{step.title}</strong>
              <span className="muted">{step.text}</span>
            </div>
            <Link className={`btn ${index === next ? 'solid' : ''}`} to={step.to}>{step.action}</Link>
          </li>
        ))}
      </ol>
    </details>
  )
}

export function HomePage() {
  const [monitor, setMonitor] = useState<Monitor | null>(null)
  const [error, setError] = useState<string | null>(null)
  const { servedModel } = useServing()
  const { byModel } = useReadiness()
  const [datasetsReady, setDatasetsReady] = useState<number | null>(null)
  const [benchmarks, setBenchmarks] = useState<{ total: number; finished: number } | null>(null)

  useEffect(() => {
    getMonitor().then(setMonitor).catch((err: unknown) => setError(errorMessage(err)))
    getDatasets().then((res) => setDatasetsReady(res.datasets.filter((d) => d.ready).length)).catch(() => setDatasetsReady(0))
    getEvalSuites()
      .then((suites) => setBenchmarks({ total: suites.length, finished: suites.filter((s) => s.status === 'succeeded').length }))
      .catch(() => setBenchmarks({ total: 0, finished: 0 }))
  }, [])

  const gpu = monitor?.gpu.gpus?.[0]
  const memUsed = gpu?.mem_used_mib
  const memTotal = gpu?.mem_total_mib
  const ready = Object.entries(byModel).filter(([, item]) => item.ready).map(([id]) => id)
  const recent = (monitor?.runs.recent ?? []).filter((run) => run.status !== 'created').slice(0, 5)
  const ollamaUp = monitor?.host.checks.some((check) => check.name === 'ollama' && check.ok)
  const steps: Step[] = [
    {
      title: 'Add a model',
      done: ready.length > 0,
      text: ready.length
        ? `${ready.length} ready: ${ready.slice(0, 3).join(', ')}${ready.length > 3 ? '…' : ''}`
        : monitor?.host.ok
          ? 'Download one from Hugging Face and serve it on this GPU, pull one into Ollama, or connect an endpoint.'
          : ollamaUp
            ? 'Pull one into Ollama (try Qwen3 0.6B, about 0.5 GB), or connect an OpenAI-compatible endpoint.'
            : 'No local GPU serving here: install Ollama, or connect an OpenAI-compatible endpoint (LM Studio, a cloud vLLM, OpenAI…).',
      to: '/models',
      action: 'Models',
    },
    {
      title: 'Pick datasets',
      done: (datasetsReady ?? 0) > 0,
      text: datasetsReady
        ? `${datasetsReady} built and ready. Add your own JSONL or Hugging Face set any time.`
        : 'Built-in sets build on first use; add your own from a JSONL file or Hugging Face.',
      to: '/datasets',
      action: 'Datasets',
    },
    {
      title: 'Run a benchmark',
      done: (benchmarks?.total ?? 0) > 0,
      text: 'Pick what to measure, the datasets and several models. Each model answers the same rows.',
      to: '/benchmark',
      action: 'Benchmarks',
    },
    {
      title: 'Read the leaderboard',
      done: (benchmarks?.finished ?? 0) > 0,
      text: 'Rank models by score, speed and energy, and open any run to see every answer.',
      to: '/leaderboard',
      action: 'Leaderboard',
    },
  ]

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Overview</h1>
          <p>Benchmark open models on your own machine: serve or connect them, run the same datasets on each, and compare.</p>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      {datasetsReady != null && benchmarks != null ? <GetStarted steps={steps} /> : null}
      {monitor ? (
        <>
          <section className="metrics">
            <article className="metric">
              <div className="k">Disk free</div>
              <div className="v">{formatGb(monitor.disk.free_gb)}</div>
              <div className="s">{formatGb(monitor.disk.used_gb)} used</div>
            </article>
            <article className="metric">
              <div className="k">GPU</div>
              <div className="v">{gpu?.name ?? 'Unavailable'}</div>
              <div className="s">{gpu?.util_pct != null ? `${gpu.util_pct}% busy` : '—'}</div>
            </article>
            <article className="metric">
              <div className="k">GPU memory</div>
              <div className="v">{memUsed != null && memTotal != null ? `${memUsed} / ${memTotal} MiB` : 'Not reported'}</div>
            </article>
            <article className="metric">
              <div className="k">Serving</div>
              <div className="v">{servedModel ?? 'Nothing serving'}</div>
              <div className="s"><Link to="/models">Models</Link></div>
            </article>
          </section>
          <Backends host={monitor.host} />
        </>
      ) : !error ? (
        <p className="muted">Loading…</p>
      ) : null}
      <section className="section">
        <h2>Ready models</h2>
        {ready.length ? (
          <div className="pill-row">
            {ready.map((id) => (
              <Link key={id} className="pill ok" to={`/run?model=${encodeURIComponent(id)}`}>{id}</Link>
            ))}
          </div>
        ) : (
          <p className="muted">No model is ready yet. Add one on <Link to="/models">Models</Link>.</p>
        )}
      </section>
      <section className="section">
        <div className="section-head">
          <h2>Recent runs</h2>
          <Link to="/runs">All runs →</Link>
        </div>
        <SortableTable<RunMeta>
          rows={recent}
          columns={runColumns}
          rowKey={(run) => run.run_id}
          empty={<p className="muted">No runs yet.</p>}
        />
      </section>
    </>
  )
}
