import { useId, useMemo, useState, type ReactNode } from 'react'
import { glossaryEntries, GLOSSARY, type GlossaryId } from '../lib/glossary'
import { Drawer } from './Drawer'

/** A label with a dotted underline: hover or focus shows the short line, click opens the full explanation. */
export function Term({ id, children }: { id: GlossaryId; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  const tipId = useId()
  const entry = GLOSSARY[id]
  return (
    <span className="term">
      <button type="button" className="term-label" aria-describedby={tipId} onClick={() => setOpen(true)}>
        {children ?? entry.term}
      </button>
      <span role="tooltip" id={tipId} className="term-tip">{entry.short}</span>
      <Drawer title={entry.term} open={open} onClose={() => setOpen(false)}>
        <p className="term-long">{entry.long}</p>
      </Drawer>
    </span>
  )
}

/** Opens a drawer with every term and a search box. */
export function GlossaryButton() {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const entries = useMemo(() => {
    const q = query.trim().toLowerCase()
    return glossaryEntries().filter((item) => !q || `${item.term} ${item.short} ${item.long}`.toLowerCase().includes(q))
  }, [query])
  return (
    <>
      <button type="button" className="btn" onClick={() => setOpen(true)}>Glossary</button>
      <Drawer title="Glossary" open={open} onClose={() => setOpen(false)}>
        <div className="glossary">
          <input
            className="search"
            type="search"
            aria-label="Search the glossary"
            placeholder="Search terms"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
          {entries.length === 0 ? <p className="muted">No term matches.</p> : null}
          <dl>
            {entries.map((item) => (
              <div key={item.id} className="glossary-item">
                <dt>{item.term}</dt>
                <dd>{item.long}</dd>
              </div>
            ))}
          </dl>
        </div>
      </Drawer>
    </>
  )
}
