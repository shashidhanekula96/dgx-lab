import { getServeStatus, jobIsActive, type ServeStatus } from '../api'
import { usePoll } from './usePoll'

/** The one model on the loopback vLLM server. Polls faster while a serve job is moving. */
export function useServing() {
  const { data, error, refresh } = usePoll<ServeStatus>(getServeStatus, 3000)
  const busy = Boolean(data && (jobIsActive(data.job) || data.status === 'starting' || data.status === 'waiting' || data.status === 'stopping'))
  return {
    serving: data,
    servedModel: data?.serving ? data.model_id : null,
    busy,
    error,
    refresh,
  }
}
