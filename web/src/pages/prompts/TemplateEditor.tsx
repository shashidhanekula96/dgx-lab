import { useEffect, useRef, useState } from 'react'
import {
  PROMPT_TASKS,
  createPrompt,
  getDatasetPreview,
  previewPrompt,
  renderTemplate,
  updatePrompt,
  type ChatMessage,
  type DatasetCard,
  type PreviewRow,
  type PromptTemplate,
} from '../../api'
import { errorMessage } from '../../lib/terms'
import { Messages } from './Messages'

const CHIPS = ['{text}', '{labels}', '{context}', '{question}', '{answer}', '{input}']
const MAX_ROWS = 20

type Field = 'system' | 'user'

/** Create or edit a prompt template, with a live preview on a sample row. */
export function TemplateEditor({ template, datasets, onSaved }: {
  template: PromptTemplate | null
  datasets: DatasetCard[]
  onSaved: () => void
}) {
  const [existing, setExisting] = useState(Boolean(template))
  const [id, setId] = useState(template?.id ?? '')
  const [task, setTask] = useState(template?.task ?? 'categorize')
  const [system, setSystem] = useState(template?.system ?? '')
  const [user, setUser] = useState(template?.user ?? '')
  const [datasetId, setDatasetId] = useState('')
  const [rows, setRows] = useState<PreviewRow[]>([])
  const [index, setIndex] = useState(0)
  const [server, setServer] = useState<ChatMessage[][] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const systemRef = useRef<HTMLTextAreaElement>(null)
  const userRef = useRef<HTMLTextAreaElement>(null)
  const [focused, setFocused] = useState<Field>('user')

  const matching = datasets.filter((item) => item.ready && item.task === task)
  const chosen = matching.find((item) => item.id === datasetId) ?? matching[0]
  const chosenId = chosen?.id

  useEffect(() => {
    if (!chosenId) return
    let current = true
    getDatasetPreview(chosenId, 'gold', MAX_ROWS)
      .then((res) => {
        if (!current) return
        setRows(res.rows as PreviewRow[])
        setIndex(0)
      })
      .catch(() => current && setRows([]))
    return () => {
      current = false
    }
  }, [chosenId])

  function edited(change: () => void) {
    change()
    setServer(null)
  }

  function insert(chip: string) {
    const area = (focused === 'system' ? systemRef : userRef).current
    const set = focused === 'system' ? setSystem : setUser
    const text = focused === 'system' ? system : user
    const start = area?.selectionStart ?? text.length
    const end = area?.selectionEnd ?? text.length
    edited(() => set(text.slice(0, start) + chip + text.slice(end)))
    requestAnimationFrame(() => {
      area?.focus()
      area?.setSelectionRange(start + chip.length, start + chip.length)
    })
  }

  async function save() {
    setBusy(true)
    setError(null)
    try {
      const body = { id: id.trim(), task, system, user }
      const saved = existing ? await updatePrompt(body.id, body) : await createPrompt(body)
      setExisting(true)
      onSaved()
      if (chosenId) {
        const res = await previewPrompt(saved.id, chosenId, 'gold')
        setServer(res.rows.map((row) => row.messages))
      }
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const row = rows[index]
  const serverMessages = server?.[index]
  const messages = serverMessages ?? (row ? renderTemplate({ system, user }, row) : [])
  const last = Math.max(0, (server ? server.length : rows.length) - 1)

  return (
    <div className="prompt-editor">
      {error ? <div className="banner">{error}</div> : null}
      <div className="form-row">
        <label className="field">
          Id
          <input value={id} disabled={existing} placeholder="e.g. categorize-terse" onChange={(event) => setId(event.target.value)} />
        </label>
        <label className="field">
          Task
          <select value={task} onChange={(event) => edited(() => setTask(event.target.value))}>
            {PROMPT_TASKS.map((item) => <option key={item} value={item}>{item}</option>)}
          </select>
        </label>
      </div>
      <label className="field">
        System
        <textarea
          ref={systemRef}
          rows={4}
          value={system}
          onFocus={() => setFocused('system')}
          onChange={(event) => edited(() => setSystem(event.target.value))}
        />
      </label>
      <label className="field">
        User
        <textarea
          ref={userRef}
          rows={5}
          value={user}
          onFocus={() => setFocused('user')}
          onChange={(event) => edited(() => setUser(event.target.value))}
        />
      </label>
      <div className="prompt-chips" aria-label="Placeholders">
        <span className="muted" title="Filled from the row at score time. Unknown names stay as written.">Insert</span>
        {CHIPS.map((chip) => (
          <button key={chip} type="button" className="prompt-chip" onMouseDown={(event) => event.preventDefault()} onClick={() => insert(chip)}>
            {chip}
          </button>
        ))}
      </div>
      <div className="prompt-editor-actions">
        <button className="btn solid" type="button" disabled={busy || !id.trim() || !user.trim()} onClick={() => void save()}>
          {existing ? 'Save' : 'Create'}
        </button>
      </div>
      <section className="prompt-preview" aria-label="Preview">
        <div className="prompt-preview-head">
          <h3>{server ? 'Saved render' : 'Live preview'}</h3>
          <select value={chosenId ?? ''} aria-label="Preview dataset" onChange={(event) => edited(() => setDatasetId(event.target.value))}>
            {matching.length === 0 ? <option value="">No {task} dataset</option> : null}
            {matching.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
          <button className="btn" type="button" disabled={index === 0} onClick={() => setIndex(index - 1)}>Prev</button>
          <span className="muted">Row {index}</span>
          <button className="btn" type="button" disabled={index >= last} onClick={() => setIndex(index + 1)}>Next</button>
        </div>
        {messages.length ? <Messages messages={messages} /> : <p className="muted">Pick a dataset of this task to preview.</p>}
        {row?.reference && messages.length ? <p className="muted">Expected: {row.reference}</p> : null}
      </section>
    </div>
  )
}
