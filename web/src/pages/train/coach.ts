import type { TrainMetrics } from '../../api'

export type CoachFlag = { id: 'diverging' | 'overfitting' | 'plateau' | 'grad-norm'; level: 'warn' | 'info'; title: string; text: string }

const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length
const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.floor(sorted.length / 2)]
}

/** Plain-language flags computed from the curves so far. Order is by how urgent they are. */
export function coach(metrics: TrainMetrics | null, gradClip: number): CoachFlag[] {
  if (!metrics) return []
  const flags: CoachFlag[] = []
  const steps = metrics.steps
  const losses = steps.map((s) => s.loss)

  const nan = steps.some((s) => s.loss == null || !Number.isFinite(s.loss))
  const real = losses.filter((v) => Number.isFinite(v))
  let diverging = nan
  if (!nan && real.length >= 20) {
    const start = mean(real.slice(0, 5))
    const recent = mean(real.slice(-5))
    diverging = recent > start * 1.5 && recent > Math.min(...real) * 2
  }
  if (diverging) {
    flags.push({
      id: 'diverging',
      level: 'warn',
      title: nan ? 'The loss turned into NaN' : 'The loss is climbing instead of falling',
      text: 'Updates are too large and the model is breaking down. Stop the run, lower the learning rate (try half), add a little warmup, and keep gradient clipping on.',
    })
  }

  const evals = metrics.evals.filter((e) => e.val_loss != null && Number.isFinite(e.val_loss))
  if (evals.length >= 3) {
    const [a, b, c] = evals.slice(-3)
    const window = (from: number, to: number) => {
      const inside = steps.filter((s) => s.step > from && s.step <= to && Number.isFinite(s.loss)).map((s) => s.loss)
      return inside.length ? mean(inside) : null
    }
    const first = steps.length ? steps[0].step - 1 : 0
    const trainA = window(first, a.step)
    const trainC = window(b.step, c.step)
    if ((b.val_loss as number) > (a.val_loss as number) && (c.val_loss as number) > (b.val_loss as number) && trainA != null && trainC != null && trainC < trainA) {
      flags.push({
        id: 'overfitting',
        level: 'warn',
        title: 'Starting to overfit',
        text: 'Validation loss has risen at the last two checks while training loss keeps falling: the model is memorising the training rows. Keep the best checkpoint, use fewer epochs, lower the learning rate, or turn on early stopping.',
      })
    }
  }

  if (!diverging && steps.length >= 20) {
    const last = steps[steps.length - 1].step
    const early = real.length ? steps.filter((s) => s.step > last * 0.5 && s.step <= last * 0.75 && Number.isFinite(s.loss)).map((s) => s.loss) : []
    const late = steps.filter((s) => s.step > last * 0.75 && Number.isFinite(s.loss)).map((s) => s.loss)
    if (early.length >= 3 && late.length >= 3) {
      const before = mean(early)
      const after = mean(late)
      if (before > 0 && (before - after) / before < 0.01) {
        flags.push({
          id: 'plateau',
          level: 'info',
          title: 'Loss has levelled off',
          text: 'Training loss improved by less than 1% over the last quarter of the steps. More of the same will not help much: stop here, or try a higher learning rate or a larger rank if the validation score is still low.',
        })
      }
    }
  }

  const norms = steps.slice(-20).map((s) => s.grad_norm).filter((v): v is number => v != null && Number.isFinite(v))
  if (norms.length >= 5) {
    const limit = gradClip > 0 ? Math.max(gradClip * 5, 5) : 50
    if (median(norms) > limit) {
      flags.push({
        id: 'grad-norm',
        level: 'warn',
        title: 'Very large updates',
        text: `The typical gradient norm is ${median(norms).toFixed(1)}, far above the clipping limit${gradClip > 0 ? ` of ${gradClip}` : ''}. Every step is being cut down, which slows learning. Lower the learning rate, or check for rows with unusual length.`,
      })
    }
  }
  return flags
}
