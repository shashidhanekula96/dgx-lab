import type { EvalSuiteSummary } from '../../api'
import type { GlossaryId } from '../../lib/glossary'
import type { Tone } from '../../lib/tone'

/** How each headline metric is named in tables, with its glossary entry when it has one. */
export const METRICS: Record<string, { label: string; term?: GlossaryId }> = {
  exact_match: { label: 'Exact calls', term: 'toolCalling' },
  name_accuracy: { label: 'Right function' },
  arg_accuracy: { label: 'Right arguments' },
  irrelevance_accuracy: { label: 'Holds back', term: 'irrelevance' },
  format_validity_rate: { label: 'Readable replies' },
  faithfulness: { label: 'Faithfulness', term: 'faithfulness' },
  answer_relevancy: { label: 'Relevancy', term: 'answerRelevancy' },
  context_precision: { label: 'Context precision', term: 'contextPrecision' },
  context_recall: { label: 'Context recall', term: 'contextRecall' },
  answer_correctness: { label: 'Correctness', term: 'answerCorrectness' },
  rubric_mean: { label: 'Rubric score', term: 'rubricScore' },
  win_rate: { label: 'Win rate', term: 'winRate' },
  checks_pass_rate: { label: 'Checks met' },
  accuracy: { label: 'Accuracy' },
  macro_f1: { label: 'Macro F1' },
  mean_f1: { label: 'Token F1' },
  rouge1: { label: 'ROUGE-1' },
  success_rate: { label: 'Passed' },
  instruction_accuracy: { label: 'Instructions met' },
  one_minus_brier: { label: 'Calibration (1 − Brier)' },
  judge_score_mean: { label: 'Judge score', term: 'judgeModel' },
}

export const metricLabel = (key: string) => METRICS[key]?.label ?? key.replaceAll('_', ' ')

/** 0..1 as a whole percent; scores here are shares, so percent reads faster than three decimals. */
export function pct(value: number | null | undefined): string {
  return value == null || Number.isNaN(value) ? '—' : `${Math.round(value * 100)}%`
}

/** Which way the slice table is grouped for each kind. */
export const SLICE_LABEL: Record<string, string> = { tools: 'Request type', rag: 'Question type', expertise: 'Domain' }

/** Plain names for tool-call categories and RAG question types; domains read fine as they are. */
export const SLICE_NAMES: Record<string, string> = {
  simple: 'One tool offered',
  multiple: 'Pick among several',
  parallel: 'Several calls at once',
  irrelevance: 'No tool fits',
  direct: 'Answer in a passage',
  'look-alike': 'Look-alike product nearby',
  unanswerable: 'Not in the passages',
}

export const PHASES = [
  { id: 'generating', label: 'Answering' },
  { id: 'judging', label: 'Judging' },
  { id: 'complete', label: 'Done' },
] as const

const SUITE_TONE: Record<string, Tone> = { running: 'info', succeeded: 'ok', failed: 'fail', cancelled: 'warn', interrupted: 'warn' }

export function suiteStatus(suite: Pick<EvalSuiteSummary, 'status' | 'progress'>): { tone: Tone; label: string } {
  if (suite.status === 'running') {
    const phase = suite.progress?.phase === 'judging' ? 'judging' : 'answering'
    return { tone: 'info', label: `${phase} ${suite.progress?.done ?? 0}/${suite.progress?.total ?? 0}` }
  }
  return { tone: SUITE_TONE[suite.status] ?? 'info', label: suite.status === 'succeeded' ? 'done' : suite.status }
}

/** The best scored cell of a suite, by its primary metric. */
export function bestCell(suite: Pick<EvalSuiteSummary, 'runs'>) {
  const scored = suite.runs.filter((cell) => cell.primary_value != null)
  if (!scored.length) return null
  return scored.reduce((best, cell) => ((cell.primary_value ?? 0) > (best.primary_value ?? 0) ? cell : best))
}
