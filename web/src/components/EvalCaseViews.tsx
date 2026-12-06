import type { RunCase } from '../api'
import { Term } from './Term'

type Call = { name: string; arguments: Record<string, unknown> }

const norm = (value: unknown) => String(value ?? '').trim().toLowerCase().replaceAll('_', ' ')

function parseCalls(text: string): Call[] | null {
  try {
    const value = JSON.parse(text) as unknown
    const items = Array.isArray(value) ? value : [value]
    return items.filter((item): item is Call => typeof item === 'object' && item !== null && 'name' in item).map((item) => ({
      name: String(item.name),
      arguments: (typeof item.arguments === 'object' && item.arguments) || {},
    }))
  } catch {
    return null
  }
}

const mark = (ok: boolean) => <span className={ok ? 'ok-mark' : 'fail-mark'} aria-label={ok ? 'matches' : 'does not match'}>{ok ? '✓' : '✗'}</span>

function ToolCase({ row }: { row: RunCase }) {
  const expected = parseCalls(row.reference) ?? []
  // Prefer the calls the scorer read; older runs only have the reply text.
  const made = row.calls ?? parseCalls(row.prediction)
  const remaining = [...(made ?? [])]
  const rows = expected.map((want) => {
    const index = remaining.findIndex((call) => norm(call.name) === norm(want.name))
    const got = index >= 0 ? remaining.splice(index, 1)[0] : null
    return { want, got }
  })
  return (
    <section className="section eval-case">
      <h2><Term id="toolCalling">Calls</Term></h2>
      <p className="muted">
        {row.tool_mode === 'native' ? 'Native tool calls' : 'Tools described in the prompt'} · {row.calls_made ?? 0} made, {row.calls_expected ?? 0} expected
        {row.missing_required ? ` · ${row.missing_required} required argument${row.missing_required === 1 ? '' : 's'} missing` : ''}
      </p>
      {row.abstain_expected ? (
        <p>
          No tool fits this request. {row.ok ? 'The model correctly made no call.' : 'The model called a tool anyway.'}
        </p>
      ) : null}
      {!row.abstain_expected && (row.reply_readable === false || made === null) ? (
        <div className="banner warn">The model answered in text instead of calling a function.</div>
      ) : null}
      {rows.length ? (
        <div className="table-scroll">
          <table className="eval-calls">
            <thead>
              <tr><th scope="col">Function</th><th scope="col">Argument</th><th scope="col">Expected</th><th scope="col">Got</th><th scope="col"><span className="sr-only">Match</span></th></tr>
            </thead>
            <tbody>
              {rows.flatMap(({ want, got }, callIndex) => {
                const keys = Object.keys(want.arguments)
                if (!keys.length) keys.push('')
                return keys.map((key, index) => (
                  <tr key={`${callIndex}-${key}`}>
                    {index === 0 ? (
                      <th scope="row" rowSpan={keys.length}>
                        {want.name} {mark(Boolean(got))}
                      </th>
                    ) : null}
                    <td className="mono">{key || '—'}</td>
                    <td className="mono">{key ? JSON.stringify(want.arguments[key]) : '—'}</td>
                    <td className="mono">{got && key ? JSON.stringify(got.arguments[key] ?? null) : got ? '—' : 'not called'}</td>
                    <td>{key && got ? mark(norm(got.arguments[key]) === norm(want.arguments[key])) : null}</td>
                  </tr>
                ))
              })}
            </tbody>
          </table>
        </div>
      ) : null}
      {remaining.length ? (
        <p className="eval-extra">
          {row.abstain_expected ? 'Called' : `Extra ${remaining.length === 1 ? 'call' : 'calls'}`}: <span className="mono">{remaining.map((call) => `${call.name}(${JSON.stringify(call.arguments)})`).join(', ')}</span>
        </p>
      ) : null}
    </section>
  )
}

const RAG_METRICS = [
  ['faithfulness', 'Faithfulness', 'faithfulness'],
  ['answer_relevancy', 'Relevancy', 'answerRelevancy'],
  ['context_precision', 'Context precision', 'contextPrecision'],
  ['context_recall', 'Context recall', 'contextRecall'],
  ['answer_correctness', 'Correctness', 'answerCorrectness'],
] as const

const pct = (value: number | undefined) => (value == null ? '—' : `${Math.round(value * 100)}%`)

function RagCase({ row }: { row: RunCase }) {
  return (
    <section className="section eval-case">
      <h2>Grounding</h2>
      <div className="metrics">
        {RAG_METRICS.map(([key, label, term]) => (
          <article key={key} className="metric">
            <div className="k"><Term id={term}>{label}</Term></div>
            <div className="v">{pct(row[key])}</div>
          </article>
        ))}
      </div>
      {row.claims?.length ? (
        <ol className="eval-claims">
          {row.claims.map((claim, index) => (
            <li key={index} className={claim.supported ? 'ok' : 'fail'}>
              {mark(claim.supported)} <span>{claim.text}</span>
              <small className="muted">{claim.supported ? (claim.context ? `supported by passage [${claim.context}]` : 'supported') : 'not in the passages'}</small>
            </li>
          ))}
        </ol>
      ) : (
        <p className="muted">The judge found no factual claims in the answer.</p>
      )}
      {row.contexts_useful?.length ? (
        <p className="muted">
          Useful passages: {row.contexts_useful.map((useful, index) => (useful ? `[${index + 1}]` : null)).filter(Boolean).join(' ') || 'none'} of {row.contexts_useful.length}. The passages are in the prompt below.
        </p>
      ) : null}
      {row.judge_reason ? <p className="muted">Judge on relevancy: {row.judge_reason}</p> : null}
    </section>
  )
}

function GenerationCase({ row }: { row: RunCase }) {
  const scores = Object.entries(row.criteria_scores ?? {})
  return (
    <section className="section eval-case">
      <h2><Term id="rubricScore">Judge scores</Term></h2>
      <div className="table-scroll">
        <table className="eval-calls">
          <thead>
            <tr><th scope="col">Criterion</th><th scope="col">Score</th><th scope="col">Why</th></tr>
          </thead>
          <tbody>
            {scores.map(([name, value]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td className="mono">{Math.round(value * 4 + 1)} / 5</td>
                <td>{row.criteria_reasons?.[name] || <span className="muted">—</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {row.checks_total ? <p className="muted">Instruction checks: {row.checks_passed ?? 0} of {row.checks_total} met.</p> : null}
      {row.pairwise_verdicts?.length ? (
        <>
          <h3><Term id="winRate">Against the reference</Term></h3>
          <ul className="eval-pairwise">
            {row.pairwise_verdicts.map((verdict) => {
              const candidateLetter = verdict.order === 'candidate first' ? 'A' : 'B'
              const outcome = verdict.winner === 'TIE' ? 'tie' : verdict.winner === candidateLetter ? 'model wins' : verdict.winner ? 'reference wins' : 'no verdict'
              return (
                <li key={verdict.order}>
                  <strong>{outcome}</strong> <span className="muted">({verdict.order})</span> {verdict.reason}
                </li>
              )
            })}
          </ul>
        </>
      ) : null}
    </section>
  )
}

/** The kind-specific part of a case, chosen by the fields the scorer left on it. */
export function EvalCaseDetail({ row }: { row: RunCase }) {
  if (row.calls_expected != null) return <ToolCase row={row} />
  if (row.faithfulness != null) return <RagCase row={row} />
  if (row.criteria_scores) return <GenerationCase row={row} />
  return null
}
