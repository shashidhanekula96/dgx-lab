export const W = 720
export const M = { top: 12, right: 14, bottom: 34, left: 52 }

/** Round a maximum up to a tidy tick step, and return the ticks. */
export function niceTicks(max: number, count = 4): { top: number; ticks: number[] } {
  if (!(max > 0)) return { top: 1, ticks: [0, 1] }
  const raw = max / count
  const pow = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw) ?? raw
  const ticks: number[] = []
  for (let v = 0; v <= max + step * 0.999; v += step) ticks.push(Number(v.toFixed(6)))
  return { top: ticks[ticks.length - 1], ticks }
}
