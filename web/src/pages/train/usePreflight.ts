import { useEffect, useRef, useState } from 'react'
import { getMonitor, preflightTraining, type Preflight, type TrainConfig } from '../../api'
import { errorMessage } from '../../lib/terms'

/** Debounced preflight of the config being edited. Keeps the last good answer while the next one loads. */
export function usePreflight(config: TrainConfig | null, enabled: boolean, delayMs = 450) {
  const [data, setData] = useState<Preflight | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const serial = useRef(0)
  const key = config ? JSON.stringify(config) : ''
  useEffect(() => {
    if (!config || !enabled) return
    const mine = ++serial.current
    setLoading(true)
    const timer = window.setTimeout(() => {
      preflightTraining(config)
        .then((res) => {
          if (mine !== serial.current) return
          setData(res)
          setError(null)
        })
        .catch((err: unknown) => {
          if (mine === serial.current) setError(errorMessage(err))
        })
        .finally(() => {
          if (mine === serial.current) setLoading(false)
        })
    }, delayMs)
    return () => window.clearTimeout(timer)
    // The serialized config is the real dependency.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, enabled, delayMs])
  return { preflight: data, error, loading, replace: setData }
}

/** Total GPU memory in GB as the monitor reports it; null until it answers or when it cannot tell. */
export function useGpuMemoryGb(): number | null {
  const [gb, setGb] = useState<number | null>(null)
  useEffect(() => {
    getMonitor()
      .then((res) => {
        const mib = res.gpu.gpus?.[0]?.mem_total_mib
        if (mib) setGb(Math.round(mib / 1024))
      })
      .catch(() => undefined)
  }, [])
  return gb
}

