import { getTrainRuns, trainActive, type TrainSummary } from '../api'
import { usePoll } from './usePoll'

/** The training runs list, polled. The newest active run (if any) is what the live strip and sidebar chip show. */
export function useTraining(intervalMs = 3000) {
  const { data, error, refresh } = usePoll<TrainSummary[]>(getTrainRuns, intervalMs)
  const runs = data ?? []
  const active = runs.find((item) => trainActive(item.state)) ?? null
  return { runs, loaded: data !== null, active, error, refresh }
}

export function trainPercent(run: Pick<TrainSummary, 'step' | 'total_steps'>): number {
  return run.total_steps > 0 ? Math.min(100, Math.round((run.step / run.total_steps) * 100)) : 0
}
