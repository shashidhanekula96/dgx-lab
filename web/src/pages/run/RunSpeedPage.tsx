import { useOutletContext } from 'react-router-dom'
import type { RunCase, SlowRow } from '../../api'
import { SortableTable } from '../../components/SortableTable'
import { clip, formatCount, formatDuration, formatGb, formatMetric, formatMs, promptBody } from '../../lib/format'
import { BreakdownBar, BucketBars, LatencyLine, PowerLine, type Segment } from './charts'
import type { RunOutlet } from './outlet'
import {Loading, Stat } from './parts'
import { callsNoModel } from './helpers'

const times = (value: number | null) => (value == null ? '—' : `${value.toFixed(1)}×`)

function slowAsCase(row: SlowRow): RunCase {
  return {
    id: row.id,
    prompt: row.prompt,
    reference: '',
    prediction: '',
    ok: row.ok,
    f1: row.ok ? 1 : 0,
    latency_ms: row.latency_ms,
    prompt_tokens: row.prompt_tokens ?? undefined,
    completion_tokens: row.completion_tokens ?? undefined,
  }
}

export function RunSpeedPage() {
  const { report, details, detailsLoaded, caseById, openCase } = useOutletContext<RunOutlet>()
  if (!report || !detailsLoaded) return <Loading />
  if (callsNoModel(report)) return <p className="muted">No model was called in this run, so there is no speed to show.</p>
  if (!details) return <p className="muted">Timing was not recorded for this run.</p>

  const { timing: t, energy: e } = details
  const lat = t.latency_ms
  const segments: Segment[] = []
  if (t.wall_s != null) {
    const overhead = Math.min(t.overhead_s ?? 0, t.wall_s)
    const hint = t.model_time_s != null
      ? `Requests added up to ${t.model_time_s.toFixed(0)} s of model time. With ${t.concurrency ?? 1} running at once (${times(t.parallelism)} parallel) that fits inside ${t.wall_s.toFixed(0)} s on the clock.`
      : ''
    segments.push({ key: 'model', label: 'Waiting on the model', seconds: Math.max(t.wall_s - overhead, 0), tone: 'model', hint })
    segments.push({ key: 'overhead', label: 'Everything else', seconds: overhead, tone: 'overhead', hint: 'Time not spent waiting on the model: preparing prompts, scoring, bookkeeping.' })
  }
  const hasTokens = t.tokens.completion_total != null || t.tokens.prompt_total != null

  return (
    <>
      {t.diagnosis.length ? (
        <section className="section">
          <h2>What stands out</h2>
          <ul className="diagnosis">
            {t.diagnosis.map((line) => (
              <li key={line.text} className={`diag-${line.level}`}>
                <span className={`pill ${line.level === 'warn' ? 'warn' : 'info'}`}>{line.level === 'warn' ? '⚠ Warning' : 'ℹ Note'}</span>
                <span>{line.text}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      <div className="metrics">
        <Stat label="Wall time" value={formatDuration(t.wall_s)} />
        <Stat label="Rows per second" value={formatMetric(t.rows_per_s, 1)} hint={`${formatCount(t.rows)} rows`} />
        <Stat label="Mean latency" value={formatMs(lat.mean)} />
        <Stat label="Median (p50)" value={formatMs(lat.p50)} />
        <Stat label="p95" value={formatMs(lat.p95)} />
        <Stat label="p99" value={formatMs(lat.p99)} />
        <Stat label="Slowest" value={formatMs(lat.max)} />
        <Stat
          label="Requests at once"
          value={t.concurrency != null ? String(t.concurrency) : '—'}
          hint={t.parallelism != null ? `${times(t.parallelism)} parallel` : undefined}
          title="Parallelism is the model time added up across requests divided by wall time. Near 1× means requests ran one after another."
        />
      </div>
      <section className="section">
        <h2>Where the time went</h2>
        <div className="panel pad"><BreakdownBar segments={segments} />
          {t.load_s != null ? <p className="muted caption" title="Time the last model swap took, before scoring started. It is not part of the bar.">Loading the model took {formatDuration(t.load_s)} before scoring started.</p> : null}
        </div>
      </section>
      <section className="section">
        <h2>Latency per row</h2>
        <div className="panel pad">
          <LatencyLine series={t.series} p50={lat.p50} p95={lat.p95} label="Latency for each row" />
        </div>
      </section>
      <div className="two-up">
        <section className="section">
          <h2>Latency by output length</h2>
          <div className="panel pad">
            <BucketBars buckets={t.by_completion_tokens} xLabel="Output tokens" label="Mean latency by output tokens" />
            {t.ms_per_completion_token != null ? <p className="muted caption">About {formatMetric(t.ms_per_completion_token, 0)} ms per output token.</p> : null}
          </div>
        </section>
        <section className="section">
          <h2>Latency by prompt length</h2>
          <div className="panel pad">
            <BucketBars buckets={t.by_prompt_tokens} xLabel="Prompt tokens" label="Mean latency by prompt tokens" />
            {t.ms_per_100_prompt_tokens != null ? <p className="muted caption">Each 100 prompt tokens add about {formatMetric(t.ms_per_100_prompt_tokens, 0)} ms.</p> : null}
          </div>
        </section>
      </div>
      {hasTokens ? (
        <section className="section">
          <h2>Tokens</h2>
          <div className="metrics">
            <Stat label="Prompt tokens" value={formatCount(t.tokens.prompt_total)} hint={t.tokens.prompt_mean != null ? `${formatMetric(t.tokens.prompt_mean, 1)} per row` : undefined} />
            <Stat label="Output tokens" value={formatCount(t.tokens.completion_total)} hint={t.tokens.completion_mean != null ? `${formatMetric(t.tokens.completion_mean, 1)} per row` : undefined} />
            <Stat label="Tokens per second" value={formatMetric(t.tokens.tokens_per_second_wall, 1)} hint="over wall time" />
          </div>
        </section>
      ) : null}
      <section className="section">
        <h2>GPU</h2>
        {e.energy_j != null || e.mean_power_w != null || e.peak_mem_gb != null ? (
          <>
            <div className="metrics">
              <Stat label="Energy" value={e.energy_j != null ? `${formatMetric(e.energy_j, 0)} J` : '—'} />
              <Stat label="Mean power" value={e.mean_power_w != null ? `${formatMetric(e.mean_power_w, 0)} W` : '—'} />
              <Stat label="Peak memory" value={formatGb(e.peak_mem_gb)} />
              <Stat label="Energy per 1k tokens" value={e.j_per_1k_tokens != null ? `${formatMetric(e.j_per_1k_tokens, 0)} J` : '—'} />
            </div>
            {e.power_timeline && e.power_timeline.length > 1 ? (
              <div className="panel pad gap-top"><PowerLine points={e.power_timeline} /></div>
            ) : null}
          </>
        ) : (
          <p className="muted">GPU readings were not available for this run.</p>
        )}
      </section>
      <section className="section">
        <h2>Slowest rows</h2>
        <SortableTable<SlowRow>
          rows={t.slowest}
          rowKey={(row) => row.id}
          onRowClick={(row) => openCase(caseById(row.id) ?? slowAsCase(row))}
          empty={<p className="muted">No rows recorded.</p>}
          columns={[
            { key: 'id', label: 'Row', sortValue: (row) => row.id, render: (row) => <span className="mono" title={row.id}>{row.id.split('-').pop()}</span> },
            { key: 'latency', label: 'Latency', sortValue: (row) => row.latency_ms, render: (row) => <span className="mono">{formatMs(row.latency_ms)}</span> },
            { key: 'prompt', label: 'Prompt', render: (row) => <span className="preview-cell" title={row.prompt}>{clip(promptBody(row.prompt), 70)}</span> },
            { key: 'ptok', label: 'Prompt tokens', sortValue: (row) => row.prompt_tokens, render: (row) => <span className="mono">{formatCount(row.prompt_tokens)}</span> },
            { key: 'otok', label: 'Output tokens', sortValue: (row) => row.completion_tokens, render: (row) => <span className="mono">{formatCount(row.completion_tokens)}</span> },
            { key: 'ok', label: 'Result', sortValue: (row) => row.ok, render: (row) => <span className={`pill ${row.ok ? 'ok' : 'fail'}`}>{row.ok ? 'pass' : 'miss'}</span> },
          ]}
        />
      </section>
    </>
  )
}
