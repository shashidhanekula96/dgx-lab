import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { deleteRun, getRuns, previewDeleteRun, type RunMeta, type RunMetaWithSettings } from '../api'
import { ConfirmDelete } from '../components/ConfirmDelete'
import { SortableTable, type Column } from '../components/SortableTable'
import { errorMessage } from '../lib/terms'
import { runColumns } from './runColumns'

export function RunsPage() {
  const navigate = useNavigate()
  const [runs, setRuns] = useState<RunMeta[]>([])
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [showUnscored, setShowUnscored] = useState(false)
  const [picked, setPicked] = useState<string[]>([])
  const [pending, setPending] = useState<RunMeta | null>(null)
  const [paths, setPaths] = useState<string[]>([])
  const [busy, setBusy] = useState(false)

  function reload() {
    getRuns()
      .then((res) => setRuns(res.runs))
      .catch((err: unknown) => setError(errorMessage(err)))
  }

  useEffect(reload, [])

  useEffect(() => {
    if (!pending) return
    previewDeleteRun(pending.run_id)
      .then((res) => setPaths(res.paths))
      .catch((err: unknown) => setError(errorMessage(err)))
  }, [pending])

  async function onDelete() {
    if (!pending) return
    setBusy(true)
    setError(null)
    try {
      await deleteRun(pending.run_id)
      setPicked((ids) => ids.filter((id) => id !== pending.run_id))
      setPending(null)
      reload()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  function toggle(id: string) {
    setPicked((ids) => (ids.includes(id) ? ids.filter((item) => item !== id) : [...ids, id]))
  }

  const scored = useMemo(() => runs.filter((run) => run.status !== 'created'), [runs])
  const hidden = runs.length - scored.length

  const columns: Column<RunMetaWithSettings>[] = [
    {
      key: 'pick',
      label: '',
      render: (run) => (
        <input
          type="checkbox"
          aria-label="Select to compare"
          checked={picked.includes(run.run_id)}
          onChange={() => toggle(run.run_id)}
        />
      ),
    },
    ...runColumns,
    {
      key: 'delete',
      label: '',
      render: (run) => (
        <button className="btn danger" type="button" onClick={() => setPending(run)}>
          Delete
        </button>
      ),
    },
  ]

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Runs</h1>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      <SortableTable<RunMeta>
        rows={showUnscored ? runs : scored}
        columns={columns}
        rowKey={(run) => run.run_id}
        searchText={search}
        onSearchText={setSearch}
        empty={<p className="muted">No runs yet.</p>}
        actions={(
          <>
            <button
              className="btn"
              type="button"
              disabled={picked.length !== 2}
              onClick={() => navigate(`/leaderboard/diff?left=${picked[0]}&right=${picked[1]}`)}
            >
              Compare
            </button>
            {hidden > 0 ? (
              <label>
                <input type="checkbox" checked={showUnscored} onChange={(event) => setShowUnscored(event.target.checked)} />
                {' '}Show unscored ({hidden})
              </label>
            ) : null}
          </>
        )}
      />
      {pending ? (
        <ConfirmDelete
          title="Delete this run"
          paths={paths}
          busy={busy}
          onCancel={() => setPending(null)}
          onConfirm={() => void onDelete()}
        />
      ) : null}
    </>
  )
}
