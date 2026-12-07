import { useState } from 'react'
import { stopPipeline } from '../api'
import { errorMessage } from '../lib/terms'

/** Stop the score in progress. Shared by the banner and the Run page's live panel. */
export function useStopRun() {
  const [stopping, setStopping] = useState(false)
  const [stopError, setStopError] = useState<string | null>(null)
  async function stop() {
    if (!window.confirm('Stop this run? Finished rows are discarded.')) return
    setStopping(true)
    setStopError(null)
    try {
      await stopPipeline()
    } catch (err) {
      setStopError(errorMessage(err))
    } finally {
      setStopping(false)
    }
  }
  return { stopping, stopError, stop }
}
