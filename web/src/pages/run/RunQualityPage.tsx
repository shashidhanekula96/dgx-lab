import { useOutletContext } from 'react-router-dom'
import type { QualityGate, RunCase, RunQuality } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { FailStack } from '../../components/viz/FailStack'
import { clip, formatCount, formatMetric, formatMs, formatScore, promptBody } from '../../lib/format'
import { SLICE_NAMES } from '../evals/meta'
import type { RunOutlet } from './outlet'
import { KeyValues, Loading, Verdict } from './parts'

const words = (name: string) => name.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())

function gateValue(gate: QualityGate, value: number | null) {
  return gate.name.endsWith('_ms') ? formatMs(value) : formatMetric(value)
}

function Confusions({ rows }: { rows: RunQuality['confusions'] }) {
  if (!rows.length) return <p className="muted">No mix-ups between labels.</p>
  const peak = Math.max(...rows.map((row) => row.n), 1)
  return (
    <ol className="rank panel">
      {rows.map((row) => (
        <li key={`${row.gold}-${row.pred}`}>
          <span className="rank-name">{row.gold} <span className="muted">read as</span> {row.pred}</span>
          <span className="rank-bar"><i style={{ width: `${(row.n / peak) * 100}%` }} /></span>
          <span className="mono">{formatCount(row.n)}</span>
        </li>
      ))}
    </ol>
  )
}

export function RunQualityPage() {
  const { report, details, detailsLoaded, caseById, openCase } = useOutletContext<RunOutlet>()
  if (!report || !detailsLoaded) return <Loading />
  if (!details) return <p className="muted">Quality details were not recorded for this run.</p>

  const { quality: q, settings } = details
  const total = report.insights?.n ?? report.metrics?.n ?? 0
  const slices = report.metrics?.slices ?? []
  const bySlice = [...(report.metrics?.by_slice ?? [])].sort((a, b) => a.value - b.value)
  const sliceName = report.library?.slice_by ?? 'group'
  const criteria = Object.entries(report.metrics?.criteria ?? {}).map(([name, value]) => ({ name, value }))
  const defs = Object.entries(settings.scorer.definitions ?? {})

  return (
    <>
      <Verdict report={report} details={details} />
      <section className="section">
        <h2>Targets</h2>
        <SortableTable<QualityGate>
          rows={q.gates}
          rowKey={(gate) => gate.name}
          empty={<p className="muted">No targets on this run.</p>}
          columns={[
            { key: 'gate', label: 'Gate', render: (gate) => words(gate.name) },
            { key: 'actual', label: 'Actual', render: (gate) => <span className="mono">{gateValue(gate, gate.actual)}</span> },
            { key: 'need', label: 'Needs', render: (gate) => <span className="mono">{gate.comparator} {gateValue(gate, gate.threshold)}</span> },
            { key: 'ok', label: 'Result', render: (gate) => <span className={`pill ${gate.ok ? 'ok' : 'fail'}`}>{gate.ok ? 'pass' : 'miss'}</span> },
            { key: 'what', label: 'What it checks', render: (gate) => <span className="muted">{gate.description}</span> },
          ]}
        />
      </section>
      <div className="two-up">
        <section className="section">
          <h2>Top mix-ups</h2>
          <Confusions rows={q.confusions} />
        </section>
        <section className="section">
          <h2>Why cases missed</h2>
          <div className="panel pad">
            <FailStack items={q.miss_reasons} total={total} />
          </div>
        </section>
      </div>
      {q.by_class.length ? (
        <section className="section">
          <h2>Per class, weakest first</h2>
          <SortableTable
            rows={q.by_class}
            rowKey={(row) => row.label}
            columns={[
              { key: 'label', label: 'Label', sortValue: (row) => row.label, render: (row) => row.label },
              { key: 'support', label: 'Rows', sortValue: (row) => row.support, render: (row) => <span className="mono">{formatCount(row.support)}</span> },
              { key: 'precision', label: 'Precision', sortValue: (row) => row.precision, render: (row) => <span className="mono">{formatMetric(row.precision)}</span> },
              { key: 'recall', label: 'Recall', sortValue: (row) => row.recall, render: (row) => <span className="mono">{formatMetric(row.recall)}</span> },
              { key: 'f1', label: 'F1', sortValue: (row) => row.f1, render: (row) => <span className="mono">{formatMetric(row.f1)}</span> },
            ]}
          />
        </section>
      ) : null}
      {bySlice.length ? (
        <section className="section">
          <h2>By {sliceName}, weakest first</h2>
          <SortableTable
            rows={bySlice}
            rowKey={(row) => row.name}
            columns={[
              { key: 'name', label: words(sliceName), sortValue: (row) => row.name, render: (row) => SLICE_NAMES[row.name] ?? row.name },
              { key: 'score', label: 'Score', sortValue: (row) => row.value, render: (row) => <span className="mono">{formatScore(row.primary, row.value)}</span> },
              { key: 'n', label: 'Rows', sortValue: (row) => row.n, render: (row) => <span className="mono">{formatCount(row.n)}</span> },
            ]}
          />
        </section>
      ) : null}
      {criteria.length ? (
        <section className="section">
          <h2>By criterion</h2>
          <SortableTable
            rows={criteria}
            rowKey={(row) => row.name}
            columns={[
              { key: 'name', label: 'Criterion', sortValue: (row) => row.name, render: (row) => words(row.name) },
              { key: 'score', label: 'Mean judge score', sortValue: (row) => row.value, render: (row) => <span className="mono">{formatMetric(row.value)}</span> },
            ]}
          />
        </section>
      ) : null}
      {slices.length ? (
        <section className="section">
          <h2>By prompt length</h2>
          <SortableTable
            rows={slices}
            rowKey={(row) => row.name}
            columns={[
              { key: 'name', label: 'Slice', sortValue: (row) => row.name, render: (row) => row.name },
              { key: 'score', label: 'Score', sortValue: (row) => row.value, render: (row) => <span className="mono">{formatScore(row.primary, row.value)}</span> },
              { key: 'n', label: 'Rows', sortValue: (row) => row.n, render: (row) => <span className="mono">{formatCount(row.n)}</span> },
            ]}
          />
        </section>
      ) : null}
      <section className="section">
        <h2>Worst cases</h2>
        <SortableTable<RunQuality['worst_cases'][number]>
          rows={q.worst_cases}
          rowKey={(row) => row.id}
          empty={<p className="muted">No misses.</p>}
          onRowClick={(row) =>
            openCase(
              caseById(row.id) ?? {
                id: row.id,
                prompt: row.prompt,
                reference: row.reference,
                prediction: row.prediction,
                ok: false,
                f1: 0,
                latency_ms: Number.NaN,
                fail_reason: row.reason,
              } satisfies RunCase,
            )
          }
          columns={[
            { key: 'prompt', label: 'Prompt', render: (row) => <span className="preview-cell" title={row.prompt}>{clip(promptBody(row.prompt), 70)}</span> },
            { key: 'expected', label: 'Expected', render: (row) => <span className="preview-cell">{clip(row.reference, 40)}</span> },
            { key: 'predicted', label: 'Predicted', render: (row) => <span className="preview-cell">{clip(row.prediction, 40)}</span> },
            { key: 'why', label: 'Why', render: (row) => <span className="muted">{row.reason.replaceAll('_', ' ')}</span> },
          ]}
        />
      </section>
      <section className="section">
        <h2>How it was scored</h2>
        <div className="panel pad">
          <strong>{settings.scorer.name}</strong>
          <p className="muted">{settings.scorer.description}</p>
        </div>
        {defs.length ? (
          <div className="gap-top">
            <KeyValues plain rows={defs.map(([metric, text]): [string, string] => [words(metric), text])} />
          </div>
        ) : null}
      </section>
    </>
  )
}
