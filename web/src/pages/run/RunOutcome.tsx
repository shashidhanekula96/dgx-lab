// The result card under the Run form: one run's score and gates, or a batch's cell list.
import { Link } from 'react-router-dom'
import type { PipelineResult, SweepResult } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { formatScore } from '../../lib/format'

export type Outcome = { batch: false; result: PipelineResult } | { batch: true; result: SweepResult }

type Cell = SweepResult['cells'][number]

const CELL_TONE: Record<Cell['status'], string> = { done: 'ok', skipped: 'info', failed: 'fail', unsupported: 'warn' }

const words = (name: string) => name.replaceAll('_', ' ')

function RunCard({ result }: { result: PipelineResult }) {
  const gates = result.kpi.gates
  const failed = gates.filter((gate) => !gate.ok)
  const primary = typeof result.metrics.primary === 'string' ? result.metrics.primary : null
  const value = typeof result.metrics.primary_value === 'number' ? result.metrics.primary_value : null
  return (
    <section className="panel run-outcome">
      <div className="run-outcome-score">{formatScore(primary, value)}</div>
      <div>
        Targets met {gates.length - failed.length}/{gates.length}
        {failed.length ? <span className="muted"> · failed: {failed.map((gate) => words(gate.name)).join(', ')}</span> : null}
      </div>
      <Link className="btn" to={`/runs/${result.run_id}`}>Open run</Link>
    </section>
  )
}

function BatchCard({ result }: { result: SweepResult }) {
  return (
    <SortableTable<Cell>
      rows={result.cells}
      rowKey={(cell) => `${cell.model_id}/${cell.dataset_id}`}
      columns={[
        { key: 'model', label: 'Model', sortValue: (cell) => cell.model_id, render: (cell) => cell.model_id },
        { key: 'dataset', label: 'Dataset', sortValue: (cell) => cell.dataset_id, render: (cell) => cell.dataset_id },
        {
          key: 'status',
          label: 'Result',
          sortValue: (cell) => cell.status,
          render: (cell) => (
            <>
              <span className={`pill ${CELL_TONE[cell.status]}`}>{cell.status}</span>{' '}
              {cell.run_id ? <Link to={`/runs/${cell.run_id}`}>Open run</Link> : <span className="muted">{cell.error}</span>}
            </>
          ),
        },
      ]}
    />
  )
}

export function RunOutcome({ outcome }: { outcome: Outcome }) {
  return outcome.batch ? <BatchCard result={outcome.result} /> : <RunCard result={outcome.result} />
}
