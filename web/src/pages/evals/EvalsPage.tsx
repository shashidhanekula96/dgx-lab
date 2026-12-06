import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { getEvalKinds, getEvalSuites, type EvalKind, type EvalSuiteSummary } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { StatusDot } from '../../components/StatusDot'
import { GlossaryButton, Term } from '../../components/Term'
import { usePoll } from '../../hooks/usePoll'
import { formatStamp } from '../../lib/format'
import { errorMessage } from '../../lib/terms'
import { bestCell, metricLabel, pct, suiteStatus } from './meta'
import './evals.css'

function KindCard({ kind, last }: { kind: EvalKind; last: EvalSuiteSummary | undefined }) {
  const best = last ? bestCell(last) : null
  return (
    <article className="evals-kind panel" data-testid={`eval-kind-${kind.id}`}>
      <header>
        <h2>{kind.label}</h2>
        {kind.needs_judge ? (
          <span className="pill info" title="Scored by a judge model, served once after every candidate">needs a judge</span>
        ) : (
          <span className="pill ok">no judge</span>
        )}
      </header>
      <p>{kind.summary}</p>
      <p className="muted evals-kind-metrics">Scores {kind.headline.slice(0, 4).map(metricLabel).join(', ').toLowerCase()}.</p>
      <div className="evals-kind-last">
        {last ? (
          <Link to={`/benchmark/${last.id}`}>
            Last: {last.name}
            {best ? ` · best ${best.model_id} ${pct(best.primary_value)}` : ''}
          </Link>
        ) : (
          <span className="muted">Not run yet.</span>
        )}
      </div>
      <footer>
        <Link className="btn solid" to={`/benchmark/new?kind=${kind.id}`}>New benchmark</Link>
        <Link className="btn" to={`/benchmark/new?kind=${kind.id}&sample=1`} title={`Prefills the ${kind.sample_dataset} starter set`}>
          Try the starter set
        </Link>
      </footer>
    </article>
  )
}

export function EvalsPage() {
  const navigate = useNavigate()
  const [kinds, setKinds] = useState<EvalKind[]>([])
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const suites = usePoll(getEvalSuites, 3000)

  useEffect(() => {
    getEvalKinds().then(setKinds).catch((err) => setError(errorMessage(err)))
  }, [])

  const rows = useMemo(() => suites.data ?? [], [suites.data])
  const lastByKind = useMemo(() => {
    const out: Record<string, EvalSuiteSummary> = {}
    for (const suite of rows) if (!out[suite.kind]) out[suite.kind] = suite
    return out
  }, [rows])
  const kindLabel = (id: string) => kinds.find((kind) => kind.id === id)?.label ?? id

  return (
    <div className="evals-page">
      <header className="page-head">
        <div>
          <h1>Benchmarks</h1>
          <p className="muted">
            Run several models on the same datasets and rank them. Pick what to measure, then the data and the models. Each{' '}
            <Term id="evalSuite">benchmark</Term> loads every GPU model once (Ollama and endpoint models need no loading) and, when the
            eval needs one, runs a judge model once at the end.
          </p>
        </div>
        <div className="head-actions">
          <Link className="btn" to="/run" title="Score one model on one dataset with full control over prompt and settings">Quick run</Link>
          <GlossaryButton />
        </div>
      </header>
      {error || suites.error ? <div className="banner">{error || errorMessage(suites.error)}</div> : null}

      <section className="evals-kinds" aria-label="What to measure">
        {kinds.map((kind) => (
          <KindCard key={kind.id} kind={kind} last={lastByKind[kind.id]} />
        ))}
        <article className="evals-kind panel" data-testid="eval-kind-vision">
          <header>
            <h2>Vision to decision</h2>
            <span className="pill info">image models</span>
          </header>
          <p>Turn images into a structured state with a vision model, then score text models on decisions made from that state.</p>
          <p className="muted evals-kind-metrics">Builds its own datasets from an image folder or a Hugging Face set.</p>
          <div className="evals-kind-last"><span className="muted">Has its own setup page.</span></div>
          <footer>
            <Link className="btn solid" to="/vision">Open vision experiments</Link>
          </footer>
        </article>
      </section>

      <section className="section">
        <h2>Past benchmarks</h2>
        <SortableTable<EvalSuiteSummary>
          rows={rows}
          rowKey={(suite) => suite.id}
          searchText={search}
          onSearchText={setSearch}
          onRowClick={(suite) => navigate(`/benchmark/${suite.id}`)}
          empty={
            <p className="muted">
              {suites.data ? 'No benchmarks yet. Pick what to measure above; “Try the starter set” prefills a small dataset.' : 'Loading…'}
            </p>
          }
          columns={[
            { key: 'name', label: 'Benchmark', sortValue: (suite) => suite.name, render: (suite) => <Link to={`/benchmark/${suite.id}`}>{suite.name}</Link> },
            { key: 'kind', label: 'Measures', sortValue: (suite) => kindLabel(suite.kind), render: (suite) => kindLabel(suite.kind) },
            { key: 'models', label: 'Models', sortValue: (suite) => suite.models.join(' '), render: (suite) => <span className="evals-models">{suite.models.join(', ')}</span> },
            {
              key: 'status',
              label: 'Status',
              sortValue: (suite) => suite.status,
              render: (suite) => {
                const status = suiteStatus(suite)
                return <StatusDot tone={status.tone} label={status.label} title={suite.error ?? undefined} />
              },
            },
            {
              key: 'best',
              label: 'Best',
              sortValue: (suite) => bestCell(suite)?.primary_value ?? -1,
              render: (suite) => {
                const best = bestCell(suite)
                return best ? <span><span className="mono">{pct(best.primary_value)}</span> <span className="muted">{best.model_id} · {metricLabel(best.primary ?? '')}</span></span> : <span className="muted">—</span>
              },
            },
            { key: 'created', label: 'Started', sortValue: (suite) => suite.created_at, render: (suite) => formatStamp(suite.created_at) },
          ]}
        />
      </section>
    </div>
  )
}
