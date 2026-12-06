import { useCallback, useEffect, useState } from 'react'
import { CHAT_ENGINES, getDatasets, getModelCards, getPrompts, type DatasetCard, type ModelCardDetail, type PromptTemplate } from '../api'
import { useReadiness } from '../hooks/useReadiness'
import { useServing } from '../hooks/useServing'
import { errorMessage } from '../lib/terms'
import { Playground } from './prompts/Playground'
import { TemplatesPanel } from './prompts/TemplatesPanel'
import './prompts.css'

// Prompts tab: prompt templates, and a playground to try settings on any ready chat model.
export function PromptsPage() {
  const [templates, setTemplates] = useState<PromptTemplate[]>([])
  const [datasets, setDatasets] = useState<DatasetCard[]>([])
  const [models, setModels] = useState<ModelCardDetail[]>([])
  const [error, setError] = useState<string | null>(null)
  const { servedModel } = useServing()
  const { byModel } = useReadiness()
  const [picked, setPicked] = useState('')

  const reloadTemplates = useCallback(() => {
    getPrompts().then((res) => setTemplates(res.prompts)).catch((err) => setError(errorMessage(err)))
  }, [])
  const reloadModels = useCallback(() => {
    getModelCards().then((res) => setModels(res.models)).catch((err) => setError(errorMessage(err)))
  }, [])

  useEffect(() => {
    reloadTemplates()
    reloadModels()
    getDatasets().then((res) => setDatasets(res.datasets)).catch((err) => setError(errorMessage(err)))
  }, [reloadTemplates, reloadModels])

  // The served vLLM model plus every reachable Ollama / endpoint model.
  const choices = models.filter((model) =>
    model.engine === 'vllm' ? model.id === servedModel : CHAT_ENGINES.has(model.engine) && byModel[model.id]?.ready)
  const served = choices.find((model) => model.id === picked) ?? choices.find((model) => model.id === servedModel) ?? choices[0]

  return (
    <div className="prompts-page">
      <header className="page-head">
        <div>
          <h1>Prompts</h1>
          <p>Write prompt templates, then try them with any settings on a ready model. Nothing you try here is saved as a run.</p>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      <TemplatesPanel templates={templates} datasets={datasets} onChanged={reloadTemplates} />
      <Playground model={served} choices={choices} onPick={setPicked} datasets={datasets} templates={templates} onSaved={reloadModels} />
    </div>
  )
}
