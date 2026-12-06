import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { getBoards, getDatasets, getLibraries, type DatasetCard, type Leaderboard, type LibraryPack } from '../api'
import { SortableTable } from '../components/SortableTable'
import { formatMetric, formatRows, runLabel } from '../lib/format'
import { SPLIT_HINT, SPLITS, errorMessage, modeLabel } from '../lib/terms'
import { statusLabel, statusTone } from '../lib/tone'
import { CompareNav } from './compare/CompareNav'
import { metricWords } from './compare/links'
import './compare.css'

type Board = Leaderboard['boards'][number]
type BoardRun = Board['runs'][number]

function BoardTable({ board, scorer }: { board: Board; scorer: string }) {
  return (
    <section className="section">
      <h2>{scorer} · {formatRows(board.row_limit)} rows</h2>
      <SortableTable<BoardRun>
        rows={board.runs}
        rowKey={(run) => run.run_id}
        columns={[
          {
            key: 'model',
            label: 'Model',
            sortValue: (run) => run.model_id,
            render: (run) =>
              run.runner === 'oracle' || run.runner === 'baseline' ? <span className="muted">{modeLabel(run.runner)}</span> : run.model_id,
          },
          {
            key: 'score',
            label: board.primary ? metricWords(board.primary) : 'Score',
            sortValue: (run) => run.primary_value,
            render: (run) => <span className="mono">{formatMetric(run.primary_value)}</span>,
          },
          {
            key: 'status',
            label: 'Gates',
            sortValue: (run) => run.status,
            render: (run) => (run.status ? <span className={`pill ${statusTone(run.status)}`}>{statusLabel(run.status)}</span> : null),
          },
          {
            key: 'run',
            label: 'Run',
            sortValue: (run) => run.run_id,
            render: (run) => <Link to={`/runs/${run.run_id}`}>{runLabel(run.run_id)}</Link>,
          },
        ]}
      />
    </section>
  )
}

export function CompareLeaderboard() {
  const [params, setParams] = useSearchParams()
  const [datasets, setDatasets] = useState<DatasetCard[]>([])
  const [libraries, setLibraries] = useState<LibraryPack[]>([])
  const [board, setBoard] = useState<Leaderboard | null>(null)
  const [error, setError] = useState<string | null>(null)
  const datasetId = params.get('dataset') ?? datasets.find((d) => d.ready)?.id ?? ''
  const split = params.get('split') ?? 'gold'

  useEffect(() => {
    getDatasets().then((res) => setDatasets(res.datasets)).catch((err) => setError(errorMessage(err)))
    getLibraries().then((res) => setLibraries(res.libraries)).catch((err) => setError(errorMessage(err)))
  }, [])

  useEffect(() => {
    if (!datasetId) return
    let current = true
    getBoards(datasetId, split)
      .then((next) => {
        if (!current) return
        setBoard(next)
        setError(null)
      })
      .catch((err) => {
        if (current) setError(errorMessage(err))
      })
    return () => {
      current = false
    }
  }, [datasetId, split])

  function set(key: string, value: string) {
    const next = new URLSearchParams(params)
    next.set(key, value)
    if (key === 'split' && !next.get('dataset')) next.set('dataset', datasetId)
    setParams(next, { replace: true })
  }

  const scorerName = (id: string) => libraries.find((l) => l.id === id)?.name ?? id
  const boards = board && board.dataset_id === datasetId && board.split === split ? board.boards.filter((b) => b.runs.length) : null
  return (
    <>
      <header className="page-head">
        <div>
          <h1>Leaderboard</h1>
          <p>Best runs on one dataset.</p>
        </div>
      </header>
      <CompareNav />
      {error ? <div className="banner">{error}</div> : null}
      <div className="form-row cmp-pickers">
        <label className="field">
          Dataset
          <select value={datasetId} onChange={(e) => set('dataset', e.target.value)}>
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        </label>
        <label className="field" title={SPLIT_HINT}>
          Split
          <select value={split} onChange={(e) => set('split', e.target.value)}>
            {SPLITS.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
      </div>
      {boards && boards.length === 0 ? <p className="muted">No runs on this dataset and split.</p> : null}
      {boards?.map((b) => <BoardTable key={`${b.library_id}-${b.dataset_sha256}-${b.row_limit}`} board={b} scorer={scorerName(b.library_id)} />)}
    </>
  )
}
