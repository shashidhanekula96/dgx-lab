import { useCallback, useEffect, useRef, useState } from 'react'

/** Calls `load` now and every `intervalMs`. Keeps the last good value; `error` is the last failure. */
export function usePoll<T>(load: () => Promise<T>, intervalMs: number) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<unknown>(null)
  const loadRef = useRef(load)
  useEffect(() => {
    loadRef.current = load
  }, [load])

  const refresh = useCallback(async () => {
    try {
      const next = await loadRef.current()
      setData(next)
      setError(null)
      return next
    } catch (err) {
      setError(err)
      return null
    }
  }, [])

  useEffect(() => {
    let timer: number | undefined
    let stop = false
    const tick = async () => {
      await refresh()
      if (!stop) timer = window.setTimeout(tick, intervalMs)
    }
    void tick()
    return () => {
      stop = true
      window.clearTimeout(timer)
    }
  }, [refresh, intervalMs])

  return { data, error, refresh }
}
