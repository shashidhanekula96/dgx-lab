import { createContext, useContext } from 'react'
import type { TrainSummary } from '../api'

export const TrainingContext = createContext<TrainSummary | null>(null)

/** The training run in progress, if any. */
export const useActiveTraining = () => useContext(TrainingContext)
