import { useMemo } from 'react'
import { getReadiness, type ModelReadiness } from '../api'
import { usePoll } from './usePoll'

export type Ready = { ready: boolean; reason: string | null; row: ModelReadiness }

/** Whether each model can score right now, and why not. Same source for Models, Run and Arena. */
export function useReadiness() {
  const { data, error, refresh } = usePoll(getReadiness, 10000)
  const byModel = useMemo(() => {
    const out: Record<string, Ready> = {}
    for (const row of data?.models ?? []) {
      out[row.model_id] = { ready: row.serving, reason: row.serving ? null : row.blocker, row }
    }
    return out
  }, [data])
  return { byModel, tokenSet: data?.token_set ?? null, error, refresh }
}
