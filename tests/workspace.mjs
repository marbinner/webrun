import assert from 'node:assert/strict'

// A fresh browser context exercises first-launch preferences without replacing
// the checkpoints or pinned metrics used by the rest of the browser suite.
export async function checkWorkspace(browser, url) {
  const page = await browser.newPage({ viewport: { width: 1366, height: 840 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  const click = (name) => page.getByRole('button', { name, exact: true }).click()
  const done = () => page.locator('.runbar .status', { hasText: 'Completed' }).waitFor()
  const size = async (shape) => {
    await click('Resize Loss')
    await click(shape)
  }
  const matches = (columns, rows) =>
    page.waitForFunction(
      ([w, h]) => {
        const panel = (id) =>
          document.querySelector('[data-panel="' + id + '"] .panel')?.getBoundingClientRect()
        const a = panel('boundary'),
          b = panel('objective')
        const root = document.querySelector('.dashboard')
        if (!a || !b || !root) return false
        const gap = parseFloat(getComputedStyle(root).columnGap)
        return (
          Math.abs(b.width - (w * a.width + (w - 1) * gap)) < 2 &&
          Math.abs(b.height - (h * a.height + (h - 1) * gap)) < 2 &&
          root.scrollWidth <= root.clientWidth + 1
        )
      },
      [columns, rows],
    )
  try {
    await page.goto(url)
    await done()
    await size('2 × 2')
    await matches(2, 2)
    await click('Collapse Loss')
    await click('Open Loss')
    await matches(2, 2)
    await size('3 × 2')
    await matches(3, 2)
    await page.reload()
    await done()
    await matches(3, 2)
    await click('Compact panels')
    await matches(2, 2)
    await page.reload()
    await done()
    await matches(2, 2)
    assert.equal(
      await page.getByRole('button', { name: 'Compact panels' }).getAttribute('aria-pressed'),
      'false',
    )
    await click('Compact panels')
    await matches(3, 2)
    await page.setViewportSize({ width: 375, height: 760 })
    await matches(1, 2)
    await page.setViewportSize({ width: 1366, height: 840 })
    await matches(3, 2)
    await click('Reset layout')
    await matches(1, 1)
    const preset = page.getByLabel('Experiment preset', { exact: true })
    assert.equal(await preset.inputValue(), 'Two moons · MLP')
    assert.ok((await preset.locator('optgroup[label="Standard"] option').count()) >= 12)
    await preset.selectOption('1D CNN')
    assert.equal(await page.getByLabel('Model', { exact: true }).inputValue(), 'CNN')
    assert.equal(await page.getByLabel('Dataset', { exact: true }).inputValue(), 'XOR')
    assert.match(await page.locator('.run-title').innerText(), /Run 01/)
    await click('Browse experiment presets')
    assert.equal(await page.locator('.preset-intro h2').innerText(), '1D CNN')
    await click('Close')
    await page.getByLabel('Layer width', { exact: true }).fill('9')
    assert.equal(await preset.inputValue(), '')
    await click('Reset settings')
    assert.equal(await preset.inputValue(), 'Two moons · MLP')
    await click('Presets')
    await page.getByLabel('Search presets').fill('does not exist')
    await click('Clear search')
    await click('Edge of stability')
    await click('Run preset')
    await page.locator('.run-title', { hasText: 'Run 02' }).waitFor()
    await done()
    assert.equal(await page.getByLabel('Stability reference').inputValue(), 'With 2/η')
    await click('Presets')
    await page.getByLabel('Search presets').fill('two paths')
    assert.equal(await page.locator('.preset-intro h2').innerText(), 'Two paths, one gradient')
    await click('Run preset')
    await page.locator('.run-title', { hasText: 'Run 03' }).waitFor()
    await done()
    await click('Graph')
    await page.getByLabel('Gradient heatmap').waitFor()
    assert.equal(await page.locator('.tensor-title h2').textContent(), 'h')
    await click('Presets')
    await click('Lost updates in BF16')
    await click('Preview sweep')
    assert.equal(await page.getByLabel('Sweep metric').inputValue(), 'Stalled updates')
    assert.equal(await page.locator('.heatmap button').count(), 12)
    assert.match(await page.locator('.sweeps h1').textContent(), /preview/)
    await page.locator('.sweep-side .primary').click()
    const previous = page.locator('.sweeps .page-head p', {
      hasText: '24 / 24 complete · 0 diverged · 0 errors',
    })
    await previous.waitFor({ timeout: 60000 })
    await click('Presets')
    await click('Can a line solve XOR?')
    await click('Preview sweep')
    assert.match(await page.locator('.sweeps .page-head p').textContent(), /9 configurations/)
    assert.equal(await page.getByLabel('Sweep metric').inputValue(), 'Accuracy')
    await click('Show last sweep')
    await previous.waitFor()
    await page.setViewportSize({ width: 375, height: 760 })
    await click('Presets')
    await click('Attention in two dimensions')
    await click('Load settings')
    assert.equal(await page.getByLabel('Model', { exact: true }).inputValue(), 'Transformer')
    assert.equal(await preset.inputValue(), 'Attention in two dimensions')
    await preset.selectOption('Logistic regression')
    assert.equal(await page.getByLabel('Model', { exact: true }).inputValue(), 'Linear')
    assert.match(await page.locator('.run-title').innerText(), /Run 03/)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.setViewportSize({ width: 1366, height: 840 })
    await preset.selectOption('Residual MLP')
    await page.locator('.sidewrap .primary').click()
    await page.locator('.run-title', { hasText: 'Run 04' }).waitFor()
    await done()
    assert.equal(await page.getByLabel('Gradient grouping').inputValue(), 'By layer')
    assert.deepEqual(errors, [])
    console.log('Panel sizes, saved preferences, preset runs, sweep preview and mobile settings passed')
  } finally {
    await page.close()
  }
}
