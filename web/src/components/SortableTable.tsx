import { useEffect, useMemo, useState, type ReactNode } from 'react'

export type Column<T> = {
  key: string
  label: string
  sortValue?: (row: T) => string | number | boolean | null | undefined
  render: (row: T) => ReactNode
}

function compareValues(a: string | number | boolean | null | undefined, b: string | number | boolean | null | undefined) {
  if (a == null && b == null) return 0
  if (a == null) return 1
  if (b == null) return -1
  if (typeof a === 'number' && typeof b === 'number') return a - b
  if (typeof a === 'boolean' && typeof b === 'boolean') return Number(a) - Number(b)
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' })
}

export function SortableTable<T>({
  rows,
  columns,
  rowKey,
  searchText,
  onSearchText,
  onRowClick,
  rowClassName,
  empty,
  actions,
}: {
  rows: T[]
  columns: Column<T>[]
  rowKey: (row: T) => string
  searchText?: string
  onSearchText?: (value: string) => void
  onRowClick?: (row: T) => void
  rowClassName?: (row: T) => string
  empty?: ReactNode
  actions?: ReactNode
}) {
  const [sortKey, setSortKey] = useState<string | null>(null)
  const [dir, setDir] = useState<'asc' | 'desc'>('asc')
  const [page, setPage] = useState(0)
  const pageSize = 40

  const filtered = useMemo(() => {
    const q = (searchText ?? '').trim().toLowerCase()
    if (!q) return rows
    return rows.filter((row) =>
      columns.some((col) => String(col.sortValue?.(row) ?? '').toLowerCase().includes(q)),
    )
  }, [columns, rows, searchText])

  const sorted = useMemo(() => {
    const col = columns.find((item) => item.key === sortKey)
    if (!col?.sortValue) return filtered
    const copy = [...filtered]
    copy.sort((left, right) => {
      const cmp = compareValues(col.sortValue?.(left), col.sortValue?.(right))
      return dir === 'asc' ? cmp : -cmp
    })
    return copy
  }, [columns, dir, filtered, sortKey])

  useEffect(() => {
    setPage(0)
  }, [searchText, sortKey, dir, rows])

  const pageCount = Math.max(1, Math.ceil(sorted.length / pageSize))
  const safePage = Math.min(page, pageCount - 1)
  const visible = sorted.slice(safePage * pageSize, safePage * pageSize + pageSize)

  function onSort(key: string) {
    if (sortKey === key) {
      setDir((value) => (value === 'asc' ? 'desc' : 'asc'))
      return
    }
    setSortKey(key)
    setDir('asc')
  }

  return (
    <div>
      {onSearchText || actions ? (
        <div className="toolbar">
          {onSearchText ? (
            <input
              className="search"
              value={searchText ?? ''}
              onChange={(event) => onSearchText(event.target.value)}
              placeholder="Search"
            />
          ) : null}
          {actions}
        </div>
      ) : null}
      <div className="panel table-scroll">
        {sorted.length === 0 ? (
          empty ?? <p className="muted">No rows.</p>
        ) : (
          <table className={onRowClick ? 'pick' : undefined}>
            <thead>
              <tr>
                {columns.map((col) => (
                  <th key={col.key}>
                    {col.sortValue ? (
                      <button type="button" className="th-sort" onClick={() => onSort(col.key)}>
                        {col.label}
                        {sortKey === col.key ? (dir === 'asc' ? ' ↑' : ' ↓') : ''}
                      </button>
                    ) : (
                      col.label
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visible.map((row) => (
                <tr
                  key={rowKey(row)}
                  className={rowClassName?.(row)}
                  onClick={onRowClick ? () => onRowClick(row) : undefined}
                >
                  {columns.map((col) => (
                    <td key={col.key}>{col.render(row)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {sorted.length > pageSize ? (
        <div className="toolbar">
          <button className="btn" type="button" disabled={safePage === 0} onClick={() => setPage(safePage - 1)}>
            Previous
          </button>
          <span className="muted">
            {safePage * pageSize + 1}–{Math.min(sorted.length, (safePage + 1) * pageSize)} of {sorted.length}
          </span>
          <button className="btn" type="button" disabled={safePage >= pageCount - 1} onClick={() => setPage(safePage + 1)}>
            Next
          </button>
        </div>
      ) : null}
    </div>
  )
}
