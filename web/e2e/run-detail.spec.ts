import { expect, test } from '@playwright/test'

// A scored qwen3-8b categorize run from the reference lab. Set E2E_RUN_ID to one of your own runs;
// on a fresh clone (CI) there is no such run and these tests skip.
const RUN = process.env.E2E_RUN_ID || '20261003T041657Z-9421779f'

test.beforeEach(async ({ request }) => {
  const res = await request.get(`/api/runs/${RUN}`)
  test.skip(!res.ok(), `run ${RUN} is not in this lab (set E2E_RUN_ID)`)
})

const TABS: Array<{ path: string; sections: string[] }> = [
  { path: '', sections: ['targets', 'Prompt used', 'How fast', 'How well'] },
  { path: '/prompt', sections: ['Model', 'Generation settings', 'Base prompt', 'Request sent for the first row', 'Worked example'] },
  { path: '/speed', sections: ['Where the time went', 'Latency per row', 'Latency by output length', 'Tokens', 'GPU', 'Slowest rows'] },
  { path: '/quality', sections: ['Targets', 'Top mix-ups', 'Per class, weakest first', 'Worst cases', 'How it was scored'] },
  { path: '/cases', sections: ['Only misses'] },
  { path: '/reproduce', sections: ['Versions', 'Export'] },
]

for (const tab of TABS) {
  test(`run tab ${tab.path || 'overview'} renders its sections`, async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    await page.goto(`/runs/${RUN}${tab.path}`)
    await page.waitForLoadState('networkidle')
    await expect(page.getByRole('heading', { level: 1 })).toContainText('qwen3-8b')
    for (const text of tab.sections) {
      await expect(page.locator('main').getByText(text, { exact: false }).first()).toBeVisible()
    }
    expect(errors).toEqual([])
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(2)
  })
}

test('old run paths redirect to the new tabs', async ({ page }) => {
  for (const [old, now] of [['kpis', 'quality'], ['telemetry', 'speed'], ['input', 'cases'], ['output', 'cases'], ['provenance', 'reproduce']]) {
    await page.goto(`/runs/${RUN}/${old}`)
    await expect(page).toHaveURL(new RegExp(`/runs/${RUN}/${now}$`))
  }
})

test('a slow row opens the case inspector', async ({ page }) => {
  await page.goto(`/runs/${RUN}/speed`)
  await page.locator('main table tbody tr').first().click()
  await expect(page.getByRole('dialog')).toBeVisible()
})
