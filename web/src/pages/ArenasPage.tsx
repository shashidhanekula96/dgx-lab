import { useCallback, useEffect, useRef, useState } from 'react'
import {
  getArenaBrief,
  getArenaLeaderboard,
  getArenaMatch,
  getArenaMatches,
  getArenaModels,
  playLive,
  playSeries,
  type ArenaBrief,
  type ArenaLeaderRow,
  type ArenaLog,
  type LiveModel,
  type TranscriptStep,
} from '../api'
import { useReadiness } from '../hooks/useReadiness'
import { errorMessage } from '../lib/terms'
import { HistoryPanel } from './arena/HistoryPanel'
import { LeaderboardSection } from './arena/LeaderboardSection'
import { PlayPanel } from './arena/PlayPanel'
import { RulesPanel } from './arena/RulesPanel'
import type { SeriesState } from './arena/SeriesResult'
import { Stage } from './arena/Stage'
import type { Speed } from './arena/util'
import './arena.css'

type Tab = 'play' | 'rules' | 'history'
const TABS: Array<{ id: Tab; label: string }> = [
  { id: 'play', label: 'Play' },
  { id: 'rules', label: 'Rules' },
  { id: 'history', label: 'Matches' },
]
/** Milliseconds per frame at 1x replay speed. */
const FRAME_MS = 160

const isAbort = (err: unknown) => err instanceof DOMException && err.name === 'AbortError'

export function ArenasPage() {
  const { byModel } = useReadiness()
  const [models, setModels] = useState<LiveModel[]>([])
  const [modelId, setModelId] = useState('')
  const [brief, setBrief] = useState<ArenaBrief | null>(null)
  const [briefVersion, setBriefVersion] = useState(0)
  const [tab, setTab] = useState<Tab>('play')
  const [tape, setTape] = useState<TranscriptStep[]>([])
  const [scrub, setScrub] = useState(0)
  const [result, setResult] = useState<ArenaLog | null>(null)
  const [caption, setCaption] = useState('')
  const [replayId, setReplayId] = useState<string | null>(null)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<Speed>(1)
  const [seed, setSeed] = useState('')
  const [series, setSeries] = useState<SeriesState | null>(null)
  const [matches, setMatches] = useState<ArenaLog[]>([])
  const [leaders, setLeaders] = useState<ArenaLeaderRow[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const followRef = useRef(true)
  const busyRef = useRef(false)
  const abortRef = useRef<AbortController | null>(null)
  const briefModelRef = useRef<string | null>(null)

  /** Scripted players are always ready; the others follow the shared readiness. */
  const isReady = useCallback(
    (item: LiveModel) => item.interface === 'control' || (!item.gpu_blocker && (byModel[item.id]?.ready ?? item.serving ?? false)),
    [byModel],
  )
  const nameOf = useCallback((id: string) => models.find((item) => item.id === id)?.name ?? id, [models])

  const refreshTables = useCallback(() => {
    getArenaMatches(200)
      .then((data) => setMatches(data.matches))
      .catch((err: unknown) => setError(errorMessage(err)))
    getArenaLeaderboard()
      .then((board) => setLeaders(board.rows))
      .catch((err: unknown) => setError(errorMessage(err)))
  }, [])

  useEffect(() => {
    getArenaModels()
      .then((modelData) => {
        setModels(modelData.models)
        const real = modelData.models.filter((item) => item.interface !== 'control')
        const preferred = real.find((item) => item.id === 'qwen3-8b' && item.serving)
          ?? real.find((item) => item.serving)
          ?? modelData.models.find((item) => item.serving)
          ?? real[0]
          ?? modelData.models[0]
        setModelId(preferred?.id ?? '')
      })
      .catch((err: unknown) => setError(errorMessage(err)))
    refreshTables()
  }, [refreshTables])

  useEffect(() => {
    let cancelled = false
    getArenaBrief(modelId)
      .then((opening) => {
        if (cancelled) return
        setBrief(opening)
        const sameModel = briefModelRef.current === modelId
        briefModelRef.current = modelId
        if (busyRef.current || sameModel) return
        setTape([])
        setScrub(0)
        setResult(null)
        setCaption('')
        setReplayId(null)
        setPlaying(false)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(errorMessage(err))
      })
    return () => {
      cancelled = true
    }
  }, [modelId, briefVersion])

  // Replay playback: advance one frame per tick at the chosen speed.
  useEffect(() => {
    if (!playing || busy) return
    const timer = window.setInterval(() => {
      setScrub((current) => {
        if (current >= tape.length - 1) {
          setPlaying(false)
          return current
        }
        return current + 1
      })
    }, FRAME_MS / speed)
    return () => window.clearInterval(timer)
  }, [playing, busy, speed, tape.length])

  function applyStep(step: TranscriptStep) {
    setTape((current) => {
      const next = [...current, step]
      if (followRef.current) setScrub(next.length - 1)
      return next
    })
  }

  function startRun(label: string) {
    busyRef.current = true
    setBusy(true)
    setError(null)
    setResult(null)
    setTape([])
    setScrub(0)
    setPlaying(false)
    setReplayId(null)
    setCaption(label)
    followRef.current = true
    const abort = new AbortController()
    abortRef.current = abort
    return abort
  }

  function endRun() {
    abortRef.current = null
    busyRef.current = false
    setBusy(false)
  }

  const parsedSeed = (value: string) => (value.trim() === '' ? null : Number(value.trim()))

  async function playOne(id = modelId, seedText = seed) {
    const model = models.find((item) => item.id === id)
    if (!model || !isReady(model) || busyRef.current) return
    setSeries(null)
    const seedValue = parsedSeed(seedText)
    const abort = startRun(`Live · ${model.name}${seedValue != null ? ` · seed ${seedValue}` : ''}`)
    try {
      const finished = await playLive({ model_id: id, seed: seedValue }, applyStep, abort.signal)
      setResult(finished)
      setCaption(`${model.name} · seed ${finished.seed} · ${finished.settings_label ?? ''}`.replace(/ · $/, ''))
      refreshTables()
    } catch (err) {
      if (isAbort(err)) setTimeout(refreshTables, 400)
      else setError(errorMessage(err))
    } finally {
      endRun()
    }
  }

  async function onPlaySeries(count: number) {
    const model = models.find((item) => item.id === modelId)
    if (!model || !isReady(model) || busyRef.current) return
    const seedValue = parsedSeed(seed)
    setSeries({ count, current: 0, results: [], done: false, seed: seedValue })
    const abort = startRun(`Series · ${model.name}`)
    try {
      await playSeries(
        { model_id: modelId, count, seed: seedValue },
        {
          onMatchStart: (index, matchSeed) => {
            setTape([])
            setScrub(0)
            setResult(null)
            followRef.current = true
            setCaption(`Series · ${model.name} · match ${index + 1} of ${count} · seed ${matchSeed}`)
            setSeries((current) =>
              current ? { ...current, current: index, seed: index === 0 ? matchSeed : current.seed } : current,
            )
          },
          onStep: applyStep,
          onMatchDone: (row) => {
            setResult(row)
            setSeries((current) => (current ? { ...current, results: [...current.results, row] } : current))
            refreshTables()
          },
        },
        abort.signal,
      )
      setSeries((current) => (current ? { ...current, done: true } : current))
    } catch (err) {
      setSeries((current) => (current ? { ...current, done: true, count: current.results.length || current.count } : current))
      if (isAbort(err)) setTimeout(refreshTables, 400)
      else setError(errorMessage(err))
    } finally {
      endRun()
    }
  }

  async function onReplay(row: ArenaLog) {
    if (busyRef.current) return
    setError(null)
    try {
      const trace = await getArenaMatch(row.match_id)
      setTape(trace.frames)
      setScrub(0)
      setResult(trace.match)
      setReplayId(row.match_id)
      setCaption(`Replay · ${nameOf(row.model_id)} · seed ${row.seed}${row.settings_label ? ` · ${row.settings_label}` : ''}`)
      followRef.current = false
      setPlaying(true)
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  function onAgain(row: ArenaLog) {
    const model = models.find((item) => item.id === row.model_id)
    if (!model) {
      setError(`${row.model_id} is not in the model list`)
      return
    }
    if (!isReady(model)) {
      setError(`${model.name} is not ready: ${byModel[model.id]?.reason ?? model.readiness_reason ?? 'not serving'}`)
      return
    }
    setModelId(row.model_id)
    setSeed(String(row.seed))
    setTab('play')
    void playOne(row.model_id, String(row.seed))
  }

  function onScrub(index: number) {
    followRef.current = index >= tape.length - 1
    setPlaying(false)
    setScrub(index)
  }

  function onTogglePlay() {
    if (playing) {
      setPlaying(false)
      return
    }
    if (scrub >= tape.length - 1) setScrub(0)
    followRef.current = false
    setPlaying(true)
  }

  const frame = tape[scrub]
  const screen = frame?.observation ?? brief?.observation ?? frame?.board ?? brief?.board ?? ''
  const selected = models.find((item) => item.id === modelId)
  const blocker = selected && !isReady(selected)
    ? selected.gpu_blocker ?? byModel[selected.id]?.reason ?? selected.readiness_reason ?? 'Not ready'
    : null

  return (
    <div className="arena-page">
      <header className="page-head">
        <div>
          <h1>Arena</h1>
          <p>Watch models play Snake and compare them.</p>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      <div className="arena-live">
        <Stage
          tape={tape}
          scrub={scrub}
          onScrub={onScrub}
          busy={busy}
          result={result}
          brief={brief}
          caption={caption}
          playing={playing}
          onTogglePlay={onTogglePlay}
          speed={speed}
          onSpeed={setSpeed}
        />
        <section className="section arena-side">
          <div className="arena-tabs" role="tablist" aria-label="Arena panels">
            {TABS.map((item) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                id={`arena-tab-${item.id}`}
                data-testid={`arena-tab-${item.id}`}
                aria-selected={tab === item.id}
                aria-controls={`arena-panel-${item.id}`}
                className={tab === item.id ? 'on' : ''}
                onClick={() => setTab(item.id)}
              >
                {item.label}
                {item.id === 'history' && matches.length ? <span className="arena-tab-count">{matches.length}</span> : null}
              </button>
            ))}
          </div>
          <div role="tabpanel" id="arena-panel-play" aria-labelledby="arena-tab-play" hidden={tab !== 'play'}>
            <PlayPanel
              models={models}
              modelId={modelId}
              onModel={setModelId}
              isReady={isReady}
              blocker={blocker}
              busy={busy}
              seed={seed}
              onSeed={setSeed}
              onPlayOne={() => void playOne()}
              onPlaySeries={(count) => void onPlaySeries(count)}
              onStop={() => abortRef.current?.abort()}
              series={series}
              onReplay={(row) => void onReplay(row)}
            />
          </div>
          <div role="tabpanel" id="arena-panel-rules" aria-labelledby="arena-tab-rules" hidden={tab !== 'rules'}>
            <RulesPanel
              model={selected}
              standing={brief?.rules ?? ''}
              screen={screen}
              busy={busy}
              onChanged={() => setBriefVersion((value) => value + 1)}
            />
          </div>
          <div role="tabpanel" id="arena-panel-history" aria-labelledby="arena-tab-history" hidden={tab !== 'history'}>
            <HistoryPanel
              matches={matches}
              modelId={modelId}
              nameOf={nameOf}
              replayId={replayId}
              busy={busy}
              onReplay={(row) => void onReplay(row)}
              onAgain={onAgain}
            />
          </div>
        </section>
      </div>
      <LeaderboardSection rows={leaders} nameOf={nameOf} />
    </div>
  )
}
