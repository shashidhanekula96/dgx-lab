import { expect, test } from '@playwright/test'

test('Prompts tab loads templates and the playground', async ({ page }) => {
  await page.goto('/prompts')
  await expect(page.getByRole('heading', { name: 'Prompts', level: 1 })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Templates' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Playground' })).toBeVisible()
})

test('playground returns a prediction for free text on the served model', async ({ page, request }) => {
  const serve = await request.get('/api/serve')
  const status = (await serve.json()) as { serving?: boolean }
  test.skip(!status.serving, 'Nothing is serving, so the playground has no model to call.')
  await page.goto('/prompts')
  await page.getByPlaceholder('Sent as the user message').fill('Reply with one word: the colour of the sky on a clear day.')
  await page.getByLabel('Thinking').selectOption('false')
  await page.getByLabel('Max tokens').fill('16')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await expect(page.getByRole('term').filter({ hasText: 'Prediction' })).toBeVisible({ timeout: 40_000 })
  await expect(page.getByText('Messages sent')).toBeVisible()
  await expect(page.getByText('Recent trials')).toBeVisible()
})

test('Models settings drawer shows the base prompt field', async ({ page }) => {
  await page.goto('/models')
  await page.locator('.model-actions').getByRole('button', { name: 'Settings' }).first().click()
  await expect(page.getByLabel('Base prompt')).toBeVisible()
  await expect(page.getByText('Settings in effect')).toBeVisible()
})
