import { useMemo, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import type { RunCase } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { clip, formatCount, formatMs, promptBody } from '../../lib/format'
import type { RunOutlet } from './outlet'
import { Loading } from './parts'

export function RunCasesPage() {
  const { report, cases, casesLoaded, openCase } = useOutletContext<RunOutlet>()
  const [onlyMisses, setOnlyMisses] = useState(false)
  const [search, setSearch] = useState('')
  const shown = useMemo(() => (onlyMisses ? cases.filter((row) => !row.ok) : cases), [cases, onlyMisses])

  if (!report || !casesLoaded) return <Loading />
  const misses = cases.filter((row) => !row.ok).length

  return (
    <SortableTable<RunCase>
      rows={shown}
      rowKey={(row) => row.id}
      onRowClick={openCase}
      searchText={search}
      onSearchText={setSearch}
      actions={(
        <>
          <label>
            <input type="checkbox" checked={onlyMisses} onChange={(event) => setOnlyMisses(event.target.checked)} />
            {' '}Only misses ({formatCount(misses)})
          </label>
          <span className="muted">{formatCount(shown.length)} of {formatCount(cases.length)} cases</span>
        </>
      )}
      empty={<p className="muted">No cases.</p>}
      columns={[
        { key: 'prompt', label: 'Prompt', sortValue: (row) => promptBody(row.prompt), render: (row) => <span className="preview-cell" title={row.prompt}>{clip(promptBody(row.prompt), 90)}</span> },
        { key: 'expected', label: 'Expected', sortValue: (row) => row.reference, render: (row) => <span className="preview-cell">{clip(row.reference, 30)}</span> },
        { key: 'predicted', label: 'Predicted', sortValue: (row) => row.prediction, render: (row) => <span className="preview-cell">{clip(row.prediction, 30)}</span> },
        { key: 'result', label: 'Result', sortValue: (row) => row.ok, render: (row) => <span className={`pill ${row.ok ? 'ok' : 'fail'}`}>{row.ok ? 'pass' : 'miss'}</span> },
        { key: 'latency', label: 'Latency', sortValue: (row) => row.latency_ms, render: (row) => <span className="mono">{formatMs(row.latency_ms)}</span> },
        {
          key: 'tokens',
          label: 'Tokens out / in',
          sortValue: (row) => row.completion_tokens,
          render: (row) => <span className="mono">{formatCount(row.completion_tokens)} / {formatCount(row.prompt_tokens)}</span>,
        },
      ]}
    />
  )
}
