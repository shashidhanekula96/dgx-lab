import { useState } from 'react'
import { deletePrompt, type DatasetCard, type PromptTemplate } from '../../api'
import { Drawer } from '../../components/Drawer'
import { SortableTable } from '../../components/SortableTable'
import { errorMessage } from '../../lib/terms'
import { TemplateEditor } from './TemplateEditor'

const firstLine = (text: string) => text.split('\n').find((line) => line.trim())?.trim() ?? ''

export function TemplatesPanel({ templates, datasets, onChanged }: {
  templates: PromptTemplate[]
  datasets: DatasetCard[]
  onChanged: () => void
}) {
  const [search, setSearch] = useState('')
  const [editing, setEditing] = useState<{ template: PromptTemplate | null; n: number } | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function remove(item: PromptTemplate) {
    if (!window.confirm(`Delete template ${item.id}?`)) return
    setError(null)
    try {
      await deletePrompt(item.id)
      onChanged()
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <section className="prompts-section" aria-label="Templates">
      <div className="prompts-section-head">
        <h2>Templates</h2>
        <button className="btn solid" type="button" onClick={() => setEditing({ template: null, n: Date.now() })}>New</button>
      </div>
      {error ? <div className="banner">{error}</div> : null}
      <SortableTable<PromptTemplate>
        rows={templates}
        rowKey={(item) => item.id}
        searchText={search}
        onSearchText={setSearch}
        empty={<p className="muted">No templates yet.</p>}
        columns={[
          { key: 'id', label: 'Template', sortValue: (item) => item.id, render: (item) => <b>{item.id}</b> },
          { key: 'task', label: 'Task', sortValue: (item) => item.task, render: (item) => item.task },
          {
            key: 'text',
            label: 'Starts with',
            sortValue: (item) => firstLine(item.system || item.user),
            render: (item) => <span className="muted prompts-first-line">{firstLine(item.system || item.user)}</span>,
          },
          {
            key: 'actions',
            label: '',
            render: (item) => (
              <div className="prompts-row-actions">
                <button className="btn" type="button" onClick={() => setEditing({ template: item, n: Date.now() })}>Edit</button>
                <button className="btn danger" type="button" onClick={() => void remove(item)}>Delete</button>
              </div>
            ),
          },
        ]}
      />
      <Drawer
        title={editing?.template ? `Edit ${editing.template.id}` : 'New template'}
        open={editing !== null}
        onClose={() => setEditing(null)}
      >
        {editing ? <TemplateEditor key={editing.n} template={editing.template} datasets={datasets} onSaved={onChanged} /> : null}
      </Drawer>
    </section>
  )
}
