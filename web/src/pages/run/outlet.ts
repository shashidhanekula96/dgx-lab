import type { RunCase, RunDetails, RunReport } from '../../api'

export type RunOutlet = {
  runId: string
  report: RunReport | null
  /** Null while loading or when the run has no details. */
  details: RunDetails | null
  detailsLoaded: boolean
  cases: RunCase[]
  casesLoaded: boolean
  /** Open the case inspector for a row. */
  openCase: (row: RunCase) => void
  /** A stored case by id, or null while cases are loading. */
  caseById: (id: string) => RunCase | null
}
