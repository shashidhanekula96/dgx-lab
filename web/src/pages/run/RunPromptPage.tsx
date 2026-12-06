import { useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import type { RunCase } from '../../api'
import { formatMs } from '../../lib/format'
import type { RunOutlet } from './outlet'
import {CopyBlock, KeyValues, Loading } from './parts'
import { callsNoModel, generationRows } from './helpers'

const ROLES: Record<string, string> = { system: 'System message', user: 'User message', assistant: 'Assistant message' }

function WorkedExample({ cases }: { cases: RunCase[] }) {
  const [index, setIndex] = useState(0)
  if (!cases.length) return <p className="muted">No cases stored for this run.</p>
  const at = Math.min(index, cases.length - 1)
  const row = cases[at]
  return (
    <div className="example">
      <div className="toolbar">
        <button className="btn" type="button" disabled={at === 0} onClick={() => setIndex(at - 1)}>Previous example</button>
        <span className="muted">Example {at + 1} of {cases.length}</span>
        <button className="btn" type="button" disabled={at >= cases.length - 1} onClick={() => setIndex(at + 1)}>Next example</button>
      </div>
      <div className="example-steps">
        <CopyBlock sub title="Prompt" text={row.prompt} />
        {row.raw_prediction ? <CopyBlock sub title="Raw output" text={row.raw_prediction} hint="What the model wrote before it was cleaned up" /> : null}
        <CopyBlock sub title="Parsed prediction" text={row.prediction || '(empty)'} />
        <CopyBlock sub title="Expected" text={row.reference || '(none)'} />
      </div>
      <p>
        <span className={`pill ${row.ok ? 'ok' : 'fail'}`}>{row.ok ? 'pass' : 'miss'}</span>{' '}
        <span className="muted">
          {row.fail_reason ? `${row.fail_reason.replaceAll('_', ' ')} · ` : ''}
          {formatMs(row.latency_ms)}
        </span>
      </p>
    </div>
  )
}

export function RunPromptPage() {
  const { report, details, detailsLoaded, cases, casesLoaded } = useOutletContext<RunOutlet>()
  if (!report || !detailsLoaded) return <Loading />
  if (callsNoModel(report)) return <p className="muted">No model was called in this run, so there was no prompt.</p>
  if (!details) return <p className="muted">Settings were not recorded for this run.</p>

  const { settings } = details
  const { model, generation, prompt, request_example: request } = settings
  const rows = generationRows(generation)
  const first = cases[0]

  return (
    <>
      <section className="section">
        <h2>Model</h2>
        <KeyValues
          rows={[
            ['Name', model.name],
            ['Engine', model.engine],
            ['Parameters', model.params_b != null ? `${model.params_b} B` : '—'],
            ['Revision', model.revision ?? '—'],
          ]}
        />
      </section>
      <div className="two-up">
        <section className="section">
          <h2>Generation settings</h2>
          {rows.length ? <KeyValues rows={rows} /> : <p className="muted">This model has no generation settings.</p>}
        </section>
        <div>
          <CopyBlock title="Base prompt" text={settings.system_prompt || '(none)'} hint="Sent as the system message" />
          {prompt ? (
            <section className="section">
              <h2>Prompt template</h2>
              {prompt.changed_since_run ? <div className="banner warn">This template was edited after the run. What is shown is the current text.</div> : null}
              <KeyValues rows={[['Template', prompt.id]]} />
              {prompt.system ? <CopyBlock sub title="System" text={prompt.system} /> : null}
              {prompt.user ? <CopyBlock sub title="User" text={prompt.user} /> : null}
            </section>
          ) : null}
        </div>
      </div>
      <section className="section">
        <h2>Request sent for the first row</h2>
        {request ? (
          <>
            {request.messages.map((message, i) => (
              <CopyBlock key={i} sub title={ROLES[message.role] ?? message.role} text={message.content} />
            ))}
            <CopyBlock sub title="Request settings" text={JSON.stringify(request.params, null, 2)} />
          </>
        ) : (
          <>
            <p className="muted">The full request was not recorded for this run.</p>
            {first ? <CopyBlock sub title="Stored prompt for the first row" text={first.prompt} /> : null}
          </>
        )}
      </section>
      <section className="section">
        <h2>Worked example</h2>
        {casesLoaded ? <WorkedExample cases={cases} /> : <Loading />}
      </section>
    </>
  )
}
