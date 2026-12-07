import { useEffect, useRef, useState } from 'react'
import { dataIssues, type DataIssues, type Recipe, type TrainConfig } from '../../api'
import { errorMessage } from '../../lib/terms'

/** The recipe settings that are numbers or switches, not choices of a fix. They shape the numbers the fixes show. */
export const FREE_KEYS = ['min_chars', 'max_copies', 'balance_ratio', 'tidy_whitespace'] as const

export function freeRecipe(recipe: Recipe | undefined): Recipe {
  const out: Record<string, unknown> = {}
  for (const key of FREE_KEYS) if (recipe?.[key] !== undefined) out[key] = recipe[key]
  return out as Recipe
}

/** The config the issues are asked about: the recipe keeps every row except for the free numbers, so each fix shows its own effect. */
export function issuesConfig(config: TrainConfig): TrainConfig {
  return { ...config, data: { ...config.data, recipe: freeRecipe(config.data.recipe) } }
}

/** Debounced data issues of the config being edited. Keeps the last good answer while the next one loads. */
export function useIssues(config: TrainConfig | null, enabled: boolean, delayMs = 450) {
  const [data, setData] = useState<DataIssues | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const serial = useRef(0)
  const asked = config ? issuesConfig(config) : null
  const key = asked ? JSON.stringify(asked) : ''
  useEffect(() => {
    if (!asked || !enabled) return
    const mine = ++serial.current
    setLoading(true)
    const timer = window.setTimeout(() => {
      dataIssues(asked)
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
  return { issues: data, error, loading }
}
