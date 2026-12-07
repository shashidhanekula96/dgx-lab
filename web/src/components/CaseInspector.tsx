import { type RunCase } from '../api'
import { formatMetric, formatMs } from '../lib/format'
import { EvalCaseDetail } from './EvalCaseViews'
import { Board } from './viz/Board'

export function CaseInspector({ row, onClose }: { row: RunCase; onClose: () => void }) {
  const why = row.fail_reason?.replaceAll('_', ' ')
  return (
    <div className="overlay" role="dialog" aria-modal="true" onClick={onClose}>
      <div className="modal wide" onClick={(event) => event.stopPropagation()}>
        <header className="page-head">
          <div>
            <h2>Case</h2>
          </div>
          <button className="btn" type="button" onClick={onClose}>
            Close
          </button>
        </header>
        <div className="metrics">
          <article className="metric">
            <div className="k">Result</div>
            <div className="v">{row.ok ? 'pass' : 'miss'}</div>
            {why ? <div className="s">{why}</div> : null}
          </article>
          <article className="metric">
            <div className="k">{row.judge_score != null ? 'Judge score' : 'F1'}</div>
            <div className="v">{formatMetric(row.judge_score ?? row.f1)}</div>
            {row.slice ? <div className="s">{row.slice}</div> : null}
          </article>
          <article className="metric">
            <div className="k">Latency</div>
            <div className="v">{formatMs(row.latency_ms)}</div>
            {row.completion_tokens != null || row.prompt_tokens != null ? <div className="s">{row.completion_tokens ?? '—'} output · {row.prompt_tokens ?? '—'} prompt tokens</div> : null}
          </article>
        </div>
        {row.abs_error != null ? <p className="muted">Absolute error {formatMetric(row.abs_error)} · Brier {formatMetric(row.brier)}</p> : null}
        {row.episode_return != null ? (
          <p className="muted">
            Return {formatMetric(row.episode_return)} · steps {row.steps ?? 0} · invalid moves {row.invalid_actions ?? 0}
          </p>
        ) : null}
        {row.transcript?.length ? (
          <section className="section">
            <h2>Board</h2>
            <Board state={row.transcript[row.transcript.length - 1].state} />
          </section>
        ) : null}
        <EvalCaseDetail row={row} />
        <section className="section">
          <h2>Prompt</h2>
          <pre className="full-text">{row.prompt}</pre>
        </section>
        <section className="section">
          <h2>Expected</h2>
          <pre className="full-text">{row.reference}</pre>
        </section>
        <section className="section">
          <h2>Predicted</h2>
          <pre className="full-text">{row.prediction}</pre>
        </section>
        {row.raw_prediction ? (
          <section className="section">
            <h2>Raw output</h2>
            <pre className="full-text">{row.raw_prediction}</pre>
          </section>
        ) : null}
        {why ? (
          <section className="section">
            <h2>Why it missed</h2>
            <p>{why}</p>
          </section>
        ) : null}
      </div>
    </div>
  )
}
