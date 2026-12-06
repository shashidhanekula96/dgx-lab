import { useOutletContext } from 'react-router-dom'
import type { TrainMetrics, TrainRunDetail } from '../../api'

export type TrainOutlet = {
  runId: string
  detail: TrainRunDetail
  metrics: TrainMetrics | null
  refresh: () => Promise<unknown>
}

export const useTrainOutlet = () => useOutletContext<TrainOutlet>()
