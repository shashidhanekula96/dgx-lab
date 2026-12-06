import { useCallback, useEffect, useState } from 'react'
import {
  buildDataset,
  deleteDataset,
  getDatasetReport,
  getDatasets,
  getLibraries,
  previewDeleteDataset,
  type DatasetCard,
  type DatasetReport,
  type LibraryPack,
} from '../api'
import { ConfirmDelete } from '../components/ConfirmDelete'
import { Drawer } from '../components/Drawer'
import { useJob } from '../components/JobStatus'
import { SortableTable } from '../components/SortableTable'
import { StatusDot } from '../components/StatusDot'
import { formatCount } from '../lib/format'
import { SPLITS, SPLIT_HINT, TERMS, errorMessage } from '../lib/terms'
import { AddDatasetPanel } from './AddDatasetPanel'
import { DatasetDetail } from './DatasetDetail'
import { summarizeChecks } from './datasetChecks'
import './datasets.css'

/** Build or Rebuild, with "Building 3/5" beside it while the job is queued or running. */
function BuildButton({ dataset, jobId, onStart, onDone }: { dataset: DatasetCard; jobId: string | undefined; onStart: () => void; onDone: () => void }) {
  const job = useJob(jobId ?? null, onDone)
  const active = job?.status === 'queued' || job?.status === 'running'
  const { done, total } = job?.progress ?? { done: 0, total: 0 }
  return (
    <>
      {active ? <span className="build-state">Building{total > 0 ? ` ${done}/${total}` : '…'}</span> : null}
      {job?.status === 'failed' ? <span className="build-state failed" title={job.error ?? undefined}>Build failed</span> : null}
      <button
        className="btn"
        type="button"
        disabled={active || (Boolean(jobId) && !job)}
        onClick={(event) => {
          event.stopPropagation()
          onStart()
        }}
      >
        {dataset.ready ? 'Rebuild' : 'Build'}
      </button>
    </>
  )
}

function useDeleteDataset(onDeleted: () => void, onError: (message: string) => void) {
  const [pending, setPending] = useState<DatasetCard | null>(null)
  const [paths, setPaths] = useState<string[]>([])
  const [removeLocal, setRemoveLocal] = useState(true)
  const [removeCatalog, setRemoveCatalog] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!pending) return
    let current = true
    previewDeleteDataset(pending.id, { remove_local: removeLocal, remove_catalog: removeCatalog })
      .then((res) => {
        if (current) setPaths(res.paths)
      })
      .catch((err) => {
        if (current) onError(errorMessage(err))
      })
    return () => {
      current = false
    }
  }, [pending, removeCatalog, removeLocal, onError])

  async function confirm() {
    if (!pending) return
    setBusy(true)
    try {
      await deleteDataset(pending.id, { remove_local: removeLocal, remove_catalog: removeCatalog })
      setPending(null)
      onDeleted()
    } catch (err) {
      onError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  function ask(dataset: DatasetCard) {
    setPaths([])
    setRemoveLocal(true)
    setRemoveCatalog(false)
    setPending(dataset)
  }

  const dialog = pending ? (
    <ConfirmDelete
      title={`Delete ${pending.name}`}
      paths={paths}
      busy={busy}
      extra={(
        <>
          <label>
            <input type="checkbox" checked={removeLocal} onChange={(event) => setRemoveLocal(event.target.checked)} />
            {' '}Remove downloaded data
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

export function DatasetsPage() {
  const [datasets, setDatasets] = useState<DatasetCard[]>([])
  const [libraries, setLibraries] = useState<LibraryPack[]>([])
  const [reports, setReports] = useState<Record<string, DatasetReport>>({})
  const [jobs, setJobs] = useState<Record<string, string>>({})
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [search, setSearch] = useState('')
  const [error, setError] = useState<string | null>(null)

  const loadReport = useCallback((id: string) => {
    getDatasetReport(id)
      .then((report) => setReports((prev) => ({ ...prev, [id]: report })))
      .catch(() => setReports((prev) => {
        const { [id]: _gone, ...rest } = prev
        return rest
      }))
  }, [])

  const reload = useCallback(() => {
    Promise.all([getDatasets(), getLibraries()])
      .then(([data, packs]) => {
        setDatasets(data.datasets)
        setLibraries(packs.libraries)
        for (const dataset of data.datasets) loadReport(dataset.id)
      })
      .catch((err) => setError(errorMessage(err)))
  }, [loadReport])

  useEffect(reload, [reload])

  /** After one build: new row counts for the list, and only that dataset's checks. */
  const refreshOne = useCallback((id: string) => {
    getDatasets()
      .then((data) => setDatasets(data.datasets))
      .catch((err) => setError(errorMessage(err)))
    loadReport(id)
  }, [loadReport])

  const scorerFor = (dataset: DatasetCard) =>
    libraries.find((item) => item.tasks.includes(dataset.task) && item.id !== 'judge')
    ?? libraries.find((item) => item.tasks.includes(dataset.task))

  async function build(id: string) {
    setError(null)
    try {
      const job = await buildDataset(id)
      setJobs((prev) => ({ ...prev, [id]: job.id }))
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  const remove = useDeleteDataset(reload, setError)
  const selected = datasets.find((item) => item.id === selectedId)

  return (
    <>
      <header className="page-head">
        <h1>Datasets</h1>
        <div className="page-actions">
          <button type="button" className="btn solid" onClick={() => setAdding(true)}>Add dataset</button>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      <SortableTable<DatasetCard>
        rows={datasets}
        rowKey={(dataset) => dataset.id}
        searchText={search}
        onSearchText={setSearch}
        onRowClick={(dataset) => setSelectedId(dataset.id)}
        empty={<p className="muted">No datasets yet.</p>}
        columns={[
          {
            key: 'name',
            label: TERMS.dataset,
            sortValue: (dataset) => `${dataset.name} ${dataset.id}`,
            render: (dataset) => (
              <>
                {dataset.name}
                <div className="mono muted">{dataset.id}</div>
              </>
            ),
          },
          {
            key: 'task',
            label: TERMS.task,
            sortValue: (dataset) => dataset.task,
            render: (dataset) => <span className="pill info">{dataset.task}</span>,
          },
          {
            key: 'scorer',
            label: TERMS.scorer,
            sortValue: (dataset) => scorerFor(dataset)?.name,
            render: (dataset) => scorerFor(dataset)?.name ?? '—',
          },
          ...SPLITS.slice().reverse().map((split) => ({
            key: split,
            label: split.charAt(0).toUpperCase() + split.slice(1),
            sortValue: (dataset: DatasetCard) => dataset.splits?.[split] ?? -1,
            render: (dataset: DatasetCard) => (
              <span className="num" title={split === 'gold' ? SPLIT_HINT : undefined}>{formatCount(dataset.splits?.[split])}</span>
            ),
          })),
          {
            key: 'checks',
            label: 'Checks',
            sortValue: (dataset) => summarizeChecks(reports[dataset.id]).label,
            render: (dataset) => <StatusDot {...summarizeChecks(reports[dataset.id])} />,
          },
          {
            key: 'actions',
            label: '',
            render: (dataset) => (
              <div className="row-actions">
                <BuildButton
                  dataset={dataset}
                  jobId={jobs[dataset.id]}
                  onStart={() => void build(dataset.id)}
                  onDone={() => refreshOne(dataset.id)}
                />
                <button
                  className="btn danger"
                  type="button"
                  onClick={(event) => {
                    event.stopPropagation()
                    remove.ask(dataset)
                  }}
                >
                  Delete
                </button>
              </div>
            ),
          },
        ]}
      />
      <Drawer title={selected?.name ?? 'Dataset'} open={Boolean(selected)} onClose={() => setSelectedId(null)}>
        {selected ? <DatasetDetail key={selected.id} dataset={selected} report={reports[selected.id] ?? null} /> : null}
      </Drawer>
      <Drawer title="Add dataset" open={adding} onClose={() => setAdding(false)}>
        <AddDatasetPanel
          onSaved={(id) => {
            setAdding(false)
            reload()
            void build(id)
          }}
        />
      </Drawer>
      {remove.dialog}
    </>
  )
}
