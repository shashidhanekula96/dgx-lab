import { useEffect, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { getRunRepro, runExportUrl, runMlflowUrl, type RunMetaWithSettings, type RunRepro } from '../../api'
import { errorMessage } from '../../lib/terms'
import type { RunOutlet } from './outlet'
import { CopyBlock, KeyValues } from './parts'

const SHA_LABELS: Array<[string, string]> = [
  ['dataset_sha256', 'Dataset'],
  ['prompt_sha', 'Prompt'],
  ['config_sha', 'Config'],
  ['model_revision', 'Model revision'],
  ['vllm_image', 'vLLM image'],
  ['git_commit', 'Git commit'],
]

export function RunProvenancePage() {
  const { runId, report, details } = useOutletContext<RunOutlet>()
  const [repro, setRepro] = useState<RunRepro | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    getRunRepro(runId)
      .then(setRepro)
      .catch((err: unknown) => setError(errorMessage(err)))
  }, [runId])

  const generation = (repro?.args.generation ?? {}) as Record<string, unknown>
  const label = (report?.meta as RunMetaWithSettings | undefined)?.settings_label
  const image = details?.settings.model.image

  return (
    <>
      {error ? <div className="banner">{error}</div> : null}
      {repro ? (
        <>
          <CopyBlock title="Command" text={repro.cli} />
          <CopyBlock title="curl" text={repro.curl} />
          <section className="section">
            <h2>Versions</h2>
            <KeyValues
              rows={[
                ['Settings', label ?? '—'],
                ...SHA_LABELS.map(([key, name]): [string, string] => [name, repro.shas[key] ?? '—']),
                ['Server image', image ?? '—'],
              ]}
            />
          </section>
          {Object.keys(generation).length ? (
            <section className="section">
              <h2>Generation settings</h2>
              <KeyValues rows={Object.entries(generation).map(([key, value]): [string, string] => [key.replaceAll('_', ' '), String(value)])} />
            </section>
          ) : null}
        </>
      ) : !error ? (
        <p className="muted">Loading…</p>
      ) : null}
      <section className="section">
        <h2>Export</h2>
        <div className="link-row">
          <a className="btn" href={runExportUrl(runId, 'metrics')}>Metrics JSON</a>
          <a className="btn" href={runExportUrl(runId, 'cases')}>Cases JSON</a>
          <a className="btn" href={runMlflowUrl(runId)}>MLflow zip</a>
        </div>
      </section>
    </>
  )
}
