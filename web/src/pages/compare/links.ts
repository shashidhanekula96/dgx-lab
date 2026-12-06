// Small helpers shared by the Compare tabs.

/** /run deep link for one or more models and datasets. rows is a rowsParam value, or '' for the Run default. */
export function runHref(models: string[], datasets: string[], split: string, rows: string): string {
  const params = new URLSearchParams({ model: models.join(','), dataset: datasets.join(','), split })
  if (rows) params.set('rows', rows)
  return `/run?${params}`
}

/** "p95_latency_ms" reads as "p95 latency ms". */
export const metricWords = (key: string) => key.replaceAll('_', ' ')
