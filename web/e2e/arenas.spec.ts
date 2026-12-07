import { expect, type Locator, type Page, test } from '@playwright/test'

async function overlap(left: Locator, right: Locator) {
  const a = await left.boundingBox()
  const b = await right.boundingBox()
  if (!a || !b) return false
  return a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y
}

async function pageOverflow(page: Page) {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
}

async function waitForArena(page: Page) {
  await page.goto('/arenas')
  await expect(page.getByTestId('arena-board')).toBeVisible()
  await page.getByTestId('arena-tab-rules').click()
  await expect(page.getByTestId('model-rules')).toContainText('Snake')
  await expect(page.getByTestId('model-saw')).toContainText('Heading:')
  await page.getByTestId('arena-tab-play').click()
  await expect(page.getByTestId('arena-play')).toBeVisible()
}

test.describe('Arenas layout', () => {
  test('snake board, HUD, and screen fit without overlapping', async ({ page }) => {
    await waitForArena(page)
    const hud = page.getByTestId('arena-hud')
    const board = page.getByTestId('arena-board')
    const play = page.getByTestId('arena-play')
    await expect(hud).toBeVisible()
    await expect(play).toBeVisible()
    await expect(board).toHaveAttribute('aria-label', 'Snake board')
    const hudBox = await hud.boundingBox()
    const boardBox = await board.boundingBox()
    expect(hudBox).toBeTruthy()
    expect(boardBox).toBeTruthy()
    expect(hudBox!.y + hudBox!.height).toBeLessThanOrEqual(boardBox!.y + 8)
    expect(boardBox!.height).toBeLessThan(800)
    expect(await overlap(play, board)).toBe(false)
    expect(await overlap(play, page.getByTestId('arena-model'))).toBe(false)
    expect(await pageOverflow(page)).toBeLessThanOrEqual(2)
  })

  test('there is no game picker; seed and series controls are on the Play tab', async ({ page }) => {
    await waitForArena(page)
    await expect(page.getByTestId('arena-game')).toHaveCount(0)
    await expect(page.getByTestId('arena-seed')).toBeVisible()
    await expect(page.getByTestId('arena-play-series')).toBeVisible()
  })

  test('model dropdown lists configured models, readiness, and scripted controls', async ({ page, request }) => {
    const served = await request.get('/api/arenas/models')
    expect(served.ok()).toBeTruthy()
    const body = (await served.json()) as { models: { id: string; name: string; interface: string }[] }
    await waitForArena(page)
    const options = page.getByTestId('arena-model').locator('option')
    await expect(options).toHaveCount(body.models.length)
    for (const model of body.models) {
      await expect(page.getByTestId('arena-model').locator(`option[value="${model.id}"]`)).toHaveCount(1)
    }
    expect(body.models.some((model) => model.interface === 'control')).toBe(true)
    await expect(page.getByTestId('arena-play')).toBeEnabled()
  })

  test('session log and leaderboard stay on the page', async ({ page }) => {
    await waitForArena(page)
    await page.getByTestId('arena-tab-history').click()
    await expect(page.getByTestId('session-log')).toBeVisible()
    await expect(page.getByTestId('arena-leaderboard')).toBeVisible()
  })

  test('narrow viewport stacks the stage above the controls', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await waitForArena(page)
    const board = await page.getByTestId('arena-board').boundingBox()
    const play = await page.getByTestId('arena-play').boundingBox()
    expect(board).toBeTruthy()
    expect(play).toBeTruthy()
    expect(board!.y).toBeLessThan(play!.y)
    expect(await pageOverflow(page)).toBeLessThanOrEqual(2)
  })

  test('the straight-line control plays a match and logs it', async ({ page }) => {
    await waitForArena(page)
    await page.getByTestId('arena-model').selectOption('control-straight')
    const play = page.getByTestId('arena-play')
    await play.click()
    await expect(play).toHaveText('Play', { timeout: 40_000 })
    await expect(page.getByTestId('arena-hud')).toContainText('End')
    await expect(page.getByTestId('arena-leaderboard')).toContainText('Straight line')
    await expect(page.getByTestId('arena-replay')).toBeVisible()
    await page.getByTestId('arena-tab-history').click()
    await expect(page.getByTestId('session-log')).toContainText('Straight line')
    const board = await page.getByTestId('arena-board').boundingBox()
    expect(board!.height).toBeLessThan(800)
    expect(await pageOverflow(page)).toBeLessThanOrEqual(2)
  })

  test('a seeded series shows the summary and replays from history', async ({ page }) => {
    await waitForArena(page)
    await page.getByTestId('arena-model').selectOption('control-oracle')
    await page.getByTestId('arena-seed').fill('77')
    await page.getByTestId('arena-series-count').fill('3')
    await page.getByTestId('arena-play-series').click()
    const series = page.getByTestId('arena-series')
    await expect(series).toContainText('3/3 played', { timeout: 40_000 })
    await expect(series).toContainText('seeds 77–79')
    await expect(series.locator('button.arena-bar')).toHaveCount(3)
    await expect(page.getByTestId('arena-play')).toBeEnabled()
    await page.getByTestId('arena-tab-history').click()
    const log = page.getByTestId('session-log')
    await expect(log).toContainText('77')
    await log.getByRole('button', { name: 'Replay' }).first().click()
    await expect(page.getByTestId('arena-replay-play')).toBeVisible()
    await expect(page.getByTestId('arena-summary')).toBeVisible()
  })

  test('rules can be edited, reach the models, and reset to the default', async ({ page, request }) => {
    await request.delete('/api/arenas/rules')
    await waitForArena(page)
    await page.getByTestId('arena-tab-rules').click()
    const text = page.getByTestId('arena-rules-text')
    await expect(text).not.toHaveValue('')
    const original = await text.inputValue()
    await text.fill(`${original} Edited by the layout test.`)
    await page.getByTestId('arena-rules-save').click()
    await expect(page.getByTestId('arena-rules-message')).toContainText('Saved')
    await expect(page.getByTestId('arena-rules-state')).toHaveText('edited')
    const brief = await request.get('/api/arenas/brief?model_id=laya')
    expect(((await brief.json()) as { rules: string }).rules).toContain('Edited by the layout test.')
    await page.getByTestId('arena-rules-reset').click()
    await expect(page.getByTestId('arena-rules-state')).toHaveText('default')
    await expect(text).toHaveValue(original)
  })
})

test.describe('shell routes', () => {
  for (const path of ['/', '/models', '/datasets', '/pipeline', '/runs']) {
    test(`${path} renders without horizontal overflow`, async ({ page }) => {
      await page.goto(path)
      await expect(page.getByRole('link', { name: 'Arena' })).toBeVisible()
      await expect(page.locator('.banner', { hasText: 'Unexpected token' })).toHaveCount(0)
      expect(await pageOverflow(page)).toBeLessThanOrEqual(2)
    })
  }
})
