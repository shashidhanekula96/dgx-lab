import type { ArenaBrief, ArenaLog, TranscriptStep } from '../../api'
import { Board } from '../../components/viz/Board'
import { SPEEDS, decisionMs, endLabel, levelOf, percent, type Speed } from './util'

function Summary({ result }: { result: ArenaLog }) {
  return (
    <div className="arena-summary" data-testid="arena-summary">
      <div><span>Best level</span><strong>{result.level ?? levelOf(result.score)}</strong></div>
      <div><span>Survival</span><strong>{result.survival_steps ?? result.steps} moves</strong></div>
      <div><span>Score</span><strong>{result.score}</strong></div>
      <div><span>Ended by</span><strong>{endLabel(result.end_reason)}</strong></div>
      <div><span>Legal moves</span><strong>{percent(result.legal_action_rate)}</strong></div>
      <div><span>Mean decision</span><strong>{decisionMs(result.mean_decision_latency_ms)}</strong></div>
    </div>
  )
}

function reply(frame: TranscriptStep | undefined) {
  if (!frame?.action && !frame?.raw && !frame?.error) return ''
  const parts: string[] = []
  if (frame.raw) parts.push(frame.raw)
  if (frame.error) parts.push(`Problem: ${frame.error}`)
  return parts.join('\n')
}

export function Stage({
  tape,
  scrub,
  onScrub,
  busy,
  result,
  brief,
  caption,
  playing,
  onTogglePlay,
  speed,
  onSpeed,
}: {
  tape: TranscriptStep[]
  scrub: number
  onScrub: (index: number) => void
  busy: boolean
  result: ArenaLog | null
  brief: ArenaBrief | null
  caption: string
  playing: boolean
  onTogglePlay: () => void
  speed: Speed
  onSpeed: (speed: Speed) => void
}) {
  const frame = tape[scrub]
  const board = frame?.state ?? brief?.state ?? null
  const score = frame?.score ?? brief?.state.score ?? 0
  const level = frame?.level ?? board?.level ?? levelOf(score)
  const length = frame?.length ?? brief?.state.snake?.length ?? 0
  const lastLatency = tape.slice(0, scrub + 1).reverse().find((item) => item.action)?.decision_latency_ms
  const toNext = 2 - (score % 2)
  const said = reply(frame)

  return (
    <section className="section stage-wrap">
      <div className="hud" data-testid="arena-hud">
        <span>Level <strong>{level}</strong></span>
        <span>Score <strong>{score}</strong></span>
        <span>Length <strong>{length}</strong></span>
        <span>Moves <strong>{frame?.step ?? 0}</strong></span>
        <span>Decision <strong>{decisionMs(lastLatency)}</strong></span>
        <span>Legal <strong>{result ? percent(result.legal_action_rate) : '—'}</strong></span>
        {busy ? (
          <span><strong className="thinking-label">Thinking</strong></span>
        ) : result ? (
          <span>End <strong>{endLabel(result.end_reason)}</strong></span>
        ) : null}
      </div>
      {caption ? <p className="arena-caption muted">{caption}</p> : null}
      <div className="arena-board-frame">
        {board ? <Board state={board} /> : <p className="muted">No board.</p>}
        {frame?.events?.includes('level') ? <div className="level-toast" role="status">Level {level} reached</div> : null}
      </div>
      <div className="level-progress" aria-label={`${toNext} to level ${level + 1}`}>
        <div className="level-progress-copy">
          <span>Level {level}</span>
          <span>{toNext} to level {level + 1}</span>
        </div>
        <div className="level-progress-track"><span style={{ width: `${(2 - toNext) * 50}%` }} /></div>
      </div>
      {tape.length > 1 ? (
        <div className="arena-replay-bar">
          <button
            className="btn"
            type="button"
            data-testid="arena-replay-play"
            disabled={busy}
            onClick={onTogglePlay}
            aria-label={playing ? 'Pause replay' : 'Play replay'}
          >
            {playing ? 'Pause' : 'Replay'}
          </button>
          <input
            type="range"
            data-testid="arena-replay"
            aria-label="Move"
            min={0}
            max={tape.length - 1}
            value={scrub}
            disabled={busy}
            onChange={(event) => onScrub(Number(event.target.value))}
          />
          <span className="arena-replay-count muted">{frame?.step ?? 0}/{tape[tape.length - 1]?.step ?? 0}</span>
          <div className="arena-speed" role="group" aria-label="Replay speed">
            {SPEEDS.map((value) => (
              <button
                key={value}
                type="button"
                className={`btn${value === speed ? ' active' : ''}`}
                aria-pressed={value === speed}
                onClick={() => onSpeed(value)}
              >
                {value}x
              </button>
            ))}
          </div>
        </div>
      ) : null}
      {result ? <Summary result={result} /> : null}
      <div className="arena-reply">
        <span className="muted">Move reply</span>
        <pre className="model-saw" data-testid="model-said">{said || '—'}</pre>
        {frame?.thought ? (
          <details className="arena-thought" data-testid="model-thought">
            <summary>Thought for this move</summary>
            <pre className="model-saw">{frame.thought}</pre>
          </details>
        ) : null}
      </div>
    </section>
  )
}
