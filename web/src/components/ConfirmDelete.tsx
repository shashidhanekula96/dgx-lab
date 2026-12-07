import type { ReactNode } from 'react'

export function ConfirmDelete({
  title,
  paths,
  extra,
  busy,
  error,
  onCancel,
  onConfirm,
}: {
  title: string
  paths: string[]
  extra?: ReactNode
  busy?: boolean
  error?: string | null
  onCancel: () => void
  onConfirm: () => void
}) {
  return (
    <div className="overlay" role="dialog" aria-modal="true">
      <div className="modal">
        <h2>{title}</h2>
        {paths.length === 0 ? (
          <p className="muted">Nothing on disk matches these options.</p>
        ) : (
          <details>
            <summary className="muted">
              {paths.length === 1 ? '1 item will be removed' : `${paths.length} items will be removed`}
            </summary>
            <ul className="path-list">
              {paths.map((path) => (
                <li key={path} className="mono">
                  {path}
                </li>
              ))}
            </ul>
          </details>
        )}
        {extra}
        {error ? <div className="banner">{error}</div> : null}
        <div className="form-row">
          <button className="btn" type="button" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
          <button className="btn danger" type="button" onClick={onConfirm} disabled={busy || paths.length === 0}>
            {busy ? 'Deleting' : 'Delete'}
          </button>
        </div>
      </div>
    </div>
  )
}
