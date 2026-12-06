import { expect, type Page, type Route, test } from '@playwright/test'

const KINDS = [
  { id: 'tools', label: 'Tool use', summary: 'Right functions, right arguments.', tasks: ['toolcall'], sample_dataset: 'tool-calls-v2', headline: ['exact_match', 'name_accuracy'], library_id: 'tool-call', needs_judge: false, metric_definitions: {} },
  { id: 'rag', label: 'Grounded answers (RAG)', summary: 'Answers from the passages.', tasks: ['rag'], sample_dataset: 'rag-sample', headline: ['faithfulness', 'answer_relevancy'], library_id: 'rag', needs_judge: true, metric_definitions: {} },
  { id: 'generation', label: 'Writing quality', summary: 'Open-ended answers.', tasks: ['generate'], sample_dataset: 'writing-tasks', headline: ['rubric_mean', 'win_rate'], library_id: 'gen-rubric', needs_judge: true, metric_definitions: {} },
  { id: 'expertise', label: 'Domain expertise', summary: 'Knowledge by domain.', tasks: ['expert'], sample_dataset: 'expert-sample', headline: ['accuracy'], library_id: 'expert-mcq', needs_judge: false, metric_definitions: {} },
]

const SUITE_ID = '20261014T120000-eval-suite-abc123'
const cell = (model: string, faith: number, status = 'passed') => ({
  model_id: model, dataset_id: 'rag-sample', task: 'rag', status, run_id: `20261014T120000Z-${model === 'qwen3-8b' ? 'aaaaaaaa' : 'bbbbbbbb'}`,
  primary: 'faithfulness', primary_value: faith, kpi_ok: status === 'passed', error: null,
  metrics: { faithfulness: faith, answer_relevancy: 0.9, context_precision: 0.7, context_recall: 0.95, answer_correctness: 0.6 },
  by_slice: [], criteria: {},
})
const SUITE = {
  id: SUITE_ID, name: 'RAG check', kind: 'rag', status: 'succeeded', created_at: '2026-10-14T12:00:00+00:00', finished_at: '2026-10-14T12:20:00+00:00',
  config: { name: 'RAG check', kind: 'rag', dataset_ids: ['rag-sample'], models: ['qwen3-8b', 'qwen3-0-6b'], judge_model: 'judge-big', eval_split: 'gold', limit: 20, library_id: null },
  warnings: [], estimate: { cells: 2, model_swaps: 3, candidate_calls: 40, judge_rows: 40 },
  progress: { phase: 'complete', done: 2, total: 2 },
  runs: [cell('qwen3-8b', 0.92), cell('qwen3-0-6b', 0.61, 'failed_kpi')],
}
const MODELS = [
  { id: 'qwen3-8b', name: 'Qwen3 8B', modality: 'text', installed: true, attachable: true, engine: 'vllm', tool_calling: 'native', reasoning: true, params_b: 8.2, served_name: 'qwen3-8b' },
  { id: 'ollama-qwen3-tiny', name: 'Qwen3 0.6B (Ollama)', modality: 'text', installed: true, attachable: true, engine: 'ollama', tool_calling: 'prompt', reasoning: true, params_b: 0.6, served_name: 'qwen3:0.6b', endpoint: { base_url: 'http://127.0.0.1:11434', model: 'qwen3:0.6b', remote: false } },
  { id: 'judge-big', name: 'Judge Big', modality: 'text', installed: true, attachable: true, engine: 'vllm', tool_calling: 'prompt', reasoning: false, params_b: 32, served_name: 'judge-big' },
]
const DATASETS = [
  { id: 'rag-sample', name: 'Grounded answers', task: 'rag', description: 'Fictional products.', rows: 120, ready: true, splits: { train: 48, test: 24, gold: 48 } },
  { id: 'tool-calls-v2', name: 'Tool use', task: 'toolcall', description: 'Function calling.', rows: 140, ready: true, splits: { train: 80, test: 20, gold: 40 } },
]
const LIBRARIES = [
  { id: 'rag', name: 'Grounded answer (RAG)', tasks: ['rag'], primary: 'faithfulness', scorer_id: 'rag-v1', description: 'Judge scores.', metrics: [], gates: [], judge_mode: 'rag' },
  { id: 'tool-call', name: 'Tool call', tasks: ['toolcall'], primary: 'exact_match', scorer_id: 'tool-call-v2', description: 'Calls.', metrics: [], gates: [] },
]

type Sent = { method: string; path: string; body: unknown }

async function fakeEvals(page: Page, suites: unknown[] = [SUITE]): Promise<Sent[]> {
  const sent: Sent[] = []
  const json = (route: Route, body: unknown, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })
  await page.route('**/api/evals/**', (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace(/^.*\/api\/evals/, '')
    const body = request.postData() ? JSON.parse(request.postData() as string) : null
    sent.push({ method: request.method(), path, body })
    if (path === '/kinds') return json(route, KINDS)
    if (path === '/suites' && request.method() === 'GET') return json(route, suites)
    if (path === '/suites/plan') {
      const needsJudge = body.kind === 'rag'
      return json(route, {
        config: { ...body, name: body.name ?? 'x' }, needs_judge: needsJudge,
        warnings: body.models.includes(body.judge_model) ? ['judge-big is both a candidate and the judge; models tend to rate their own answers higher'] : [],
        estimate: { cells: body.models.length, model_swaps: body.models.length + (needsJudge ? 1 : 0), candidate_calls: 20 * body.models.length, judge_rows: needsJudge ? 20 * body.models.length : 0 },
      })
    }
    if (path === '/suites' && request.method() === 'POST') return json(route, { id: SUITE_ID, kind: 'eval-suite', status: 'queued' })
    if (path === `/suites/${SUITE_ID}`) return json(route, SUITE)
    return json(route, { detail: 'Not Found' }, 404)
  })
  await page.route('**/api/models', (route) => json(route, { models: MODELS }))
  await page.route('**/api/datasets', (route) => json(route, { datasets: DATASETS }))
  await page.route('**/api/libraries', (route) => json(route, { libraries: LIBRARIES }))
  return sent
}

async function noOverflow(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(2)
}

test('hub shows every kind with its judge need, plus vision', async ({ page }) => {
  await fakeEvals(page, [])
  await page.goto('/benchmark')
  await expect(page.getByRole('heading', { level: 1, name: 'Benchmarks' })).toBeVisible()
  for (const id of ['tools', 'rag', 'generation', 'expertise', 'vision']) await expect(page.getByTestId(`eval-kind-${id}`)).toBeVisible()
  await expect(page.getByTestId('eval-kind-rag')).toContainText('needs a judge')
  await expect(page.getByTestId('eval-kind-tools')).toContainText('no judge')
  await expect(page.getByText(/No benchmarks yet/)).toBeVisible()
  await noOverflow(page)
})

test('starter link fills the wizard; the judge step warns about self-judging; start opens the suite', async ({ page }) => {
  const sent = await fakeEvals(page)
  await page.goto('/benchmark/new?kind=rag&sample=1')
  await expect(page.getByRole('heading', { level: 1, name: 'New benchmark' })).toBeVisible()
  // The kind came from the link, so the wizard opens on Data with the starter set ticked.
  await expect(page.getByRole('checkbox', { name: /Grounded answers/ })).toBeChecked()
  await page.getByRole('button', { name: 'Next' }).click()
  await page.getByRole('checkbox', { name: /Judge Big/ }).check()
  await expect(page.getByText(/also a candidate/)).toBeVisible()
  await page.getByRole('button', { name: 'Next' }).click()
  await expect(page.getByText(/both a candidate and the judge/)).toBeVisible()
  await expect(page.getByText(/answers to judge/)).toBeVisible()
  await noOverflow(page)
  await page.getByRole('button', { name: 'Start benchmark' }).click()
  await expect(page).toHaveURL(new RegExp(`/benchmark/${SUITE_ID}$`))
  const start = sent.find((item) => item.method === 'POST' && item.path === '/suites')
  expect(start?.body).toMatchObject({ kind: 'rag', dataset_ids: ['rag-sample'], judge_model: 'judge-big', eval_split: 'gold', limit: 50 })
})

test('tools suites need no judge and show how each model receives tools', async ({ page }) => {
  await fakeEvals(page)
  await page.goto('/benchmark/new?kind=tools')
  await page.getByRole('checkbox', { name: /Tool use/ }).check()
  await page.getByRole('button', { name: 'Next' }).click()
  await expect(page.getByText('native tools')).toBeVisible()
  // Every chat engine is offered, with where it runs.
  await expect(page.getByRole('checkbox', { name: /Qwen3 0.6B \(Ollama\)/ })).toBeVisible()
  await expect(page.getByText('vLLM · loads on GPU').first()).toBeVisible()
  await expect(page.locator('.evals-badges').getByText('Ollama', { exact: true })).toBeVisible()
  await expect(page.getByText('tools in prompt').first()).toBeVisible()
  await expect(page.getByText(/no judge model is needed/)).toBeVisible()
})

test('suite page shows phases, the matrix with the best model marked, and links to runs', async ({ page }) => {
  await fakeEvals(page)
  await page.goto(`/benchmark/${SUITE_ID}`)
  await expect(page.getByRole('heading', { level: 1, name: 'RAG check' })).toBeVisible()
  const matrix = page.getByTestId('suite-matrix')
  await expect(matrix).toContainText('92%')
  await expect(matrix.getByText('best').first()).toBeVisible()
  await expect(matrix).toContainText('missed a target')
  const ranking = page.getByTestId('suite-ranking')
  await expect(ranking.locator('tbody tr').first()).toContainText('qwen3-8b')
  await expect(ranking.locator('tbody tr').nth(1)).toContainText('qwen3-0-6b')
  await expect(page.getByRole('link', { name: 'Open run →' }).first()).toHaveAttribute('href', /\/runs\/20261014T120000Z-/)
  await expect(page.getByLabel('Suite progress')).toContainText('Done')
  await noOverflow(page)
})
