import { expect, type Page, test } from '@playwright/test'

// Internal names that must never reach the screen. Matched as whole words, case-insensitive.
const BANNED = [
  'runner',
  'library',
  'scorer pack',
  'decision adapter',
  'decision_adapter',
  'reference-choice',
  'profile.json',
  'cases.json',
  'row limit',
  'run matrix',
  'sweep',
  'scalar catalog',
  'rouge1',
  'completion_tokens',
  'prompt_tokens',
]

const TABS = [
  { path: '/', heading: 'Overview' },
  { path: '/datasets', heading: 'Datasets' },
  { path: '/models', heading: 'Models' },
  { path: '/train', heading: 'Train' },
  { path: '/prompts', heading: 'Prompts' },
  { path: '/run', heading: 'Quick run' },
  { path: '/benchmark', heading: 'Benchmarks' },
  { path: '/benchmark/new', heading: 'New benchmark' },
  { path: '/leaderboard', heading: 'Leaderboard' },
  { path: '/leaderboard/diff', heading: 'Leaderboard' },
  { path: '/leaderboard/rankings', heading: 'Leaderboard' },
  { path: '/runs', heading: 'Runs' },
  { path: '/arena', heading: 'Arena' },
]

async function visibleText(page: Page) {
  return page.evaluate(() => document.body.innerText.toLowerCase())
}

async function settle(page: Page, path: string) {
  await page.goto(path)
  await page.waitForLoadState('networkidle')
}

for (const tab of TABS) {
  test(`${tab.path} renders its heading and no internal names`, async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    await settle(page, tab.path)
    await expect(page.getByRole('heading', { level: 1, name: tab.heading })).toBeVisible()
    const text = await visibleText(page)
    const found = BANNED.filter((word) => new RegExp(`\\b${word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`).test(text))
    expect(found, `internal names visible on ${tab.path}`).toEqual([])
    expect(errors, `page errors on ${tab.path}`).toEqual([])
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(2)
  })
}

test('data tables keep table layout (page CSS must not restyle them)', async ({ page }) => {
  for (const path of ['/datasets', '/models', '/runs', '/leaderboard/rankings']) {
    await settle(page, path)
    const displays = await page.locator('main table').evaluateAll((tables) => tables.map((t) => getComputedStyle(t).display))
    expect(displays.every((d) => d === 'table'), `${path}: ${displays.join(',')}`).toBe(true)
  }
})

test('nav order is the user journey: set up, test, results, improve', async ({ page }) => {
  await settle(page, '/')
  const labels = await page.locator('.rail nav a').allInnerTexts()
  expect(labels).toEqual(['Overview', 'Models', 'Datasets', 'Prompts', 'Benchmarks', 'Quick run', 'Arena', 'Leaderboard', 'Runs', 'Train'])
  const groups = await page.locator('.rail-group-title').allInnerTexts()
  expect(groups.map((g) => g.toLowerCase())).toEqual(['set up', 'test', 'results', 'improve'])
})

test('overview shows the get started checklist and what this machine can run', async ({ page }) => {
  await settle(page, '/')
  await expect(page.getByRole('heading', { level: 2, name: 'Get started' })).toBeVisible()
  // Collapsed once every step is done; the steps are there either way.
  const steps = page.locator('.get-started li strong')
  await expect(steps).toHaveText(['Add a model', 'Pick datasets', 'Run a benchmark', 'Read the leaderboard'])
  await expect(page.getByText(/OpenAI-compatible endpoints: available/)).toBeVisible()
})

test('old links redirect and keep their query', async ({ page }) => {
  await settle(page, '/pipeline?dataset=bitext-category')
  await expect(page).toHaveURL(/\/run\?dataset=bitext-category$/)
  await settle(page, '/experiments')
  await expect(page).toHaveURL(/\/runs$/)
  await settle(page, '/arenas')
  await expect(page).toHaveURL(/\/arena$/)
  await settle(page, '/evals/new?kind=rag')
  await expect(page).toHaveURL(/\/benchmark\/new\?kind=rag$/)
  await settle(page, '/compare/diff?left=a&right=b')
  await expect(page).toHaveURL(/\/leaderboard\/diff\?left=a&right=b$/)
  await settle(page, '/compare/leaderboard')
  await expect(page).toHaveURL(/\/leaderboard\/rankings$/)
})

test('run deep link preselects model and dataset', async ({ page }) => {
  await settle(page, '/run?model=laya&dataset=bitext-category')
  const form = page.locator('main')
  await expect(form).toContainText('Laya')
  await expect(form).toContainText(/bitext/i)
})
