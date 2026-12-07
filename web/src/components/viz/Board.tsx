import { useEffect, useRef, useState } from 'react'
import type { BoardState } from '../../api'

const PAD = 16
const STAGE = 640

function cellSize(width: number, height: number) {
  const edge = Math.max(width, height)
  return Math.max(28, Math.min(72, Math.floor((STAGE - PAD * 2) / edge)))
}

function mix(a: number, b: number, t: number) {
  return a + (b - a) * t
}

function sameBoard(left: BoardState | null | undefined, right: BoardState) {
  return !!left && left.kind === right.kind && left.width === right.width && left.height === right.height
}

function snakePoints(previous: BoardState | null | undefined, state: BoardState, t: number) {
  const current = state.snake ?? []
  const before = previous?.snake
  if (!sameBoard(previous, state) || !before?.length || before.length !== current.length) return current
  return current.map((cell, index) => [mix(before[index][0], cell[0], t), mix(before[index][1], cell[1], t)] as [number, number])
}

function courierPoint(previous: BoardState | null | undefined, state: BoardState, t: number) {
  const next = state.position ?? state.start ?? [0, 0]
  const prior = previous?.position ?? previous?.start
  if (!sameBoard(previous, state) || !prior) return next
  return [mix(prior[0], next[0], t), mix(prior[1], next[1], t)] as [number, number]
}

function cellOrigin(x: number, y: number, height: number, cell: number) {
  return [PAD + x * cell, PAD + (height - 1 - y) * cell] as const
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
) {
  ctx.beginPath()
  ctx.roundRect(x, y, width, height, radius)
}

function drawSnakeHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  cell: number,
  direction: string | undefined,
  crashed: boolean,
) {
  const forward = direction === 'north' ? [0, -1] : direction === 'south' ? [0, 1] : direction === 'west' ? [-1, 0] : [1, 0]
  const side = [-forward[1], forward[0]]
  const centerX = x + cell / 2
  const centerY = y + cell / 2
  const radius = cell * 0.34
  const gradient = ctx.createLinearGradient(x, y, x + cell, y + cell)
  gradient.addColorStop(0, crashed ? '#ffb0a5' : '#c9ff88')
  gradient.addColorStop(1, crashed ? '#d45155' : '#62c98a')
  ctx.shadowColor = crashed ? 'rgba(239, 92, 84, .5)' : 'rgba(117, 226, 146, .4)'
  ctx.shadowBlur = cell * 0.24
  ctx.fillStyle = gradient
  ctx.beginPath()
  ctx.arc(centerX, centerY, radius, 0, Math.PI * 2)
  ctx.fill()
  ctx.shadowBlur = 0
  if (crashed) return
  ctx.fillStyle = '#102016'
  const eyeForward = cell * 0.105
  const eyeSide = cell * 0.13
  const eyeRadius = Math.max(1.8, cell * 0.055)
  for (const offset of [-eyeSide, eyeSide]) {
    ctx.beginPath()
    ctx.arc(
      centerX + forward[0] * eyeForward + side[0] * offset,
      centerY + forward[1] * eyeForward + side[1] * offset,
      eyeRadius,
      0,
      Math.PI * 2,
    )
    ctx.fill()
  }
}

export function Board({
  state,
  previous = null,
  progress,
}: {
  state: BoardState
  previous?: BoardState | null
  progress?: number
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const priorRef = useRef<BoardState | null>(null)
  const [tween, setTween] = useState({ previous: previous ?? null, t: progress ?? 1 })
  const cell = cellSize(state.width, state.height)
  const width = PAD * 2 + state.width * cell
  const height = PAD * 2 + state.height * cell

  useEffect(() => {
    if (progress != null) {
      setTween({ previous: previous ?? null, t: progress })
      priorRef.current = state
      return
    }
    const prior = priorRef.current
    priorRef.current = state
    if (!prior) {
      setTween({ previous: null, t: 1 })
      return
    }
    setTween({ previous: prior, t: 0 })
    let raf = 0
    const start = performance.now()
    const duration = window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ? 80
      : Math.max(120, 320 / Math.sqrt(Math.max(1, state.level ?? 1)))
    const tick = (now: number) => {
      const linear = Math.min(1, (now - start) / duration)
      const next = 1 - (1 - linear) ** 3
      setTween({ previous: prior, t: next })
      if (linear < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [previous, progress, state])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const ratio = window.devicePixelRatio || 1
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(height * ratio)
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.clearRect(0, 0, width, height)
    const backdrop = ctx.createLinearGradient(0, 0, width, height)
    backdrop.addColorStop(0, '#18251d')
    backdrop.addColorStop(0.58, '#111a15')
    backdrop.addColorStop(1, '#0d1411')
    ctx.fillStyle = backdrop
    roundRect(ctx, 0, 0, width, height, 12)
    ctx.fill()
    ctx.save()
    roundRect(ctx, 0, 0, width, height, 12)
    ctx.clip()

    if (state.kind === 'grid') {
      for (let y = 0; y < state.height; y += 1) {
        for (let x = 0; x < state.width; x += 1) {
          const [ox, oy] = cellOrigin(x, y, state.height, cell)
          const wall = (state.walls ?? []).some((item) => item[0] === x && item[1] === y)
          ctx.fillStyle = wall ? '#2a3330' : '#1c2822'
          roundRect(ctx, ox + 2, oy + 2, cell - 4, cell - 4, 6)
          ctx.fill()
        }
      }
      const goal = state.goal
      if (goal) {
        const [ox, oy] = cellOrigin(goal[0], goal[1], state.height, cell)
        ctx.fillStyle = '#c6f54e'
        ctx.beginPath()
        ctx.arc(ox + cell / 2, oy + cell / 2, Math.max(6, cell * 0.18), 0, Math.PI * 2)
        ctx.fill()
        ctx.strokeStyle = '#1a2208'
        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(ox + cell / 2, oy + cell * 0.22)
        ctx.lineTo(ox + cell / 2, oy + cell * 0.78)
        ctx.stroke()
      }
      const [px, py] = courierPoint(tween.previous, state, tween.t)
      const [ox, oy] = cellOrigin(px, py, state.height, cell)
      ctx.fillStyle = '#8eb7d6'
      roundRect(ctx, ox + cell * 0.2, oy + cell * 0.22, cell * 0.6, cell * 0.56, 8)
      ctx.fill()
      ctx.restore()
      return
    }

    const wallGradient = ctx.createLinearGradient(0, 0, width, height)
    wallGradient.addColorStop(0, '#66836b')
    wallGradient.addColorStop(0.5, '#354d3d')
    wallGradient.addColorStop(1, '#24352b')
    ctx.strokeStyle = wallGradient
    ctx.lineWidth = Math.max(8, cell * 0.18)
    ctx.shadowColor = 'rgba(123, 194, 126, .14)'
    ctx.shadowBlur = 18
    roundRect(ctx, PAD + cell * 0.5, PAD + cell * 0.5, (state.width - 1) * cell, (state.height - 1) * cell, Math.max(9, cell * 0.2))
    ctx.stroke()
    ctx.shadowBlur = 0
    for (let y = 1; y < state.height - 1; y += 1) {
      for (let x = 1; x < state.width - 1; x += 1) {
        const [ox, oy] = cellOrigin(x, y, state.height, cell)
        ctx.fillStyle = (x + y) % 2 === 0 ? '#17231b' : '#19261e'
        roundRect(ctx, ox + 1, oy + 1, cell - 2, cell - 2, Math.max(2, cell * 0.07))
        ctx.fill()
        ctx.strokeStyle = 'rgba(194, 228, 187, .035)'
        ctx.lineWidth = 1
        ctx.stroke()
      }
    }
    const food = state.food
    if (food) {
      const [ox, oy] = cellOrigin(food[0], food[1], state.height, cell)
      ctx.shadowColor = 'rgba(255, 121, 91, .6)'
      ctx.shadowBlur = cell * 0.34
      const pellet = ctx.createRadialGradient(
        ox + cell * 0.42,
        oy + cell * 0.39,
        cell * 0.015,
        ox + cell / 2,
        oy + cell / 2,
        cell * 0.27,
      )
      pellet.addColorStop(0, '#fff0bd')
      pellet.addColorStop(0.38, '#ffad67')
      pellet.addColorStop(1, '#e85453')
      ctx.fillStyle = pellet
      ctx.beginPath()
      ctx.arc(ox + cell / 2, oy + cell / 2, Math.max(6, cell * 0.2), 0, Math.PI * 2)
      ctx.fill()
      ctx.shadowBlur = 0
      ctx.fillStyle = 'rgba(255, 255, 255, .78)'
      ctx.beginPath()
      ctx.arc(ox + cell * 0.43, oy + cell * 0.41, Math.max(1.5, cell * 0.045), 0, Math.PI * 2)
      ctx.fill()
    }
    const points = snakePoints(tween.previous, state, tween.t)
    points.forEach((segment, index) => {
      const x = Math.min(state.width - 1, Math.max(0, segment[0]))
      const y = Math.min(state.height - 1, Math.max(0, segment[1]))
      const [ox, oy] = cellOrigin(x, y, state.height, cell)
      const head = index === 0
      if (head) {
        drawSnakeHead(ctx, ox, oy, cell, state.direction, state.alive === false)
      } else {
        const bodyGradient = ctx.createLinearGradient(ox, oy, ox + cell, oy + cell)
        bodyGradient.addColorStop(0, '#68bb75')
        bodyGradient.addColorStop(1, '#28754f')
        ctx.fillStyle = bodyGradient
        ctx.beginPath()
        ctx.arc(ox + cell / 2, oy + cell / 2, cell * 0.31, 0, Math.PI * 2)
        ctx.fill()
        ctx.fillStyle = 'rgba(222, 255, 193, .22)'
        ctx.beginPath()
        ctx.arc(ox + cell * 0.43, oy + cell * 0.4, cell * 0.06, 0, Math.PI * 2)
        ctx.fill()
      }
    })
    ctx.restore()
  }, [cell, height, state, tween, width])

  return (
    <canvas
      ref={canvasRef}
      className="stage"
      data-testid="arena-board"
      style={{ width: '100%', maxWidth: width, aspectRatio: `${width} / ${height}` }}
      role="img"
      aria-label={state.kind === 'snake' ? 'Snake board' : 'Courier board'}
    />
  )
}
