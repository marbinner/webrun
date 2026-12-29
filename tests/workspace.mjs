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
    const condition = page.locator('[data-panel="condition"] .readings strong')
    const matrix = page.getByLabel('Condition number matrix')
    await page.locator('[data-panel="condition"] .plot path[stroke-width]').first().waitFor()
    assert.equal(await matrix.inputValue(), 'W2')
    assert.equal(await condition.count(), 2)
    assert.ok((await condition.allTextContents()).every((v) => Number(v) >= 1 || v === '∞'))
    const tiles = page.locator('.dashboard .board-tile')
    const picker = page.getByRole('dialog', { name: 'Choose panels' })
    const option = (name) => picker.getByRole('checkbox', { name, exact: true })
    const search = picker.getByLabel('Search panels')
    const enabled = picker.getByRole('checkbox', { checked: true })
    assert.equal(await tiles.count(), 6)
    await click('Panels')
    assert.equal(await enabled.count(), 6)
    assert.equal(await picker.getByRole('checkbox').count(), 58)
    // A reduced selection may be empty while editing, but cannot leave a
    // blank workspace. Restore defaults and check every chart together.
    await enabled.evaluateAll((boxes) => boxes.forEach((box) => box.click()))
    assert.equal(await enabled.count(), 0)
    assert.ok(await picker.getByRole('button', { name: 'Apply' }).isDisabled())
    await picker.getByRole('checkbox').evaluateAll((boxes) => boxes.forEach((box) => box.click()))
    await click('Apply')
    assert.equal(await tiles.count(), 58)
    await page.waitForFunction(() => {
      const readings = document.querySelectorAll('.dashboard .readings')
      return (
        readings.length === 57 &&
        [...readings].every((row) => {
          const value = row.querySelector('strong')?.textContent
          return value === '∞' || (value && Number.isFinite(Number(value)))
        })
      )
    })
    await click('Panels')
    await click('Restore defaults')
    await click('Apply')
    assert.equal(await tiles.count(), 6)
    await click('Panels')
    await search.fill('no such panel')
    assert.equal(await picker.getByRole('checkbox').count(), 0)
    await click('Clear search')
    await option('Loss').uncheck()
    await page.keyboard.press('Escape')
    await click('Panels')
    assert.ok(await option('Loss').isChecked())
    await search.fill('rank')
    assert.equal(await picker.getByRole('checkbox').count(), 4)
    for (const name of ['Stable rank', 'Effective rank', 'Numerical rank']) await option(name).check()
    await search.fill('density')
    await option('Update density').check()
    await picker.getByRole('button', { name: /^Selected/ }).click()
    assert.equal(await enabled.count(), 10)
    assert.equal(await picker.getByRole('checkbox').count(), 10)
    await option('Validation accuracy').click()
    assert.equal(await option('Validation accuracy').count(), 0)
    await click('Apply')
    assert.equal(await tiles.count(), 9)
    assert.equal(await page.locator('[data-panel="accuracy"]').count(), 0)
    await matrix.selectOption('W1')
    assert.equal(await page.getByLabel('Stable rank matrix').inputValue(), 'W1')
    await page.waitForFunction(
      () => document.querySelector('[data-panel="numerical-rank"] strong')?.textContent === '2.0000',
    )
    const density = Number(
      await page.locator('[data-panel="update-density"] .readings strong').innerText(),
    )
    const effective = Number(
      await page.locator('[data-panel="effective-rank"] strong').first().innerText(),
    )
    assert.ok(effective >= 1 && effective <= 2)
    assert.ok(density > 0 && density <= 1)
    await page.locator('[data-panel="objective"]').scrollIntoViewIfNeeded()
    const key = (k) => page.keyboard.press(k)
    const cursor = async () => Number(await page.locator('.step-label b').innerText())
    for (const [k, expected] of [
      ['ArrowLeft', 299],
      ['Shift+ArrowLeft', 289],
      ['PageUp', 189],
      ['Home', 0],
      ['Shift+ArrowRight', 10],
      ['PageDown', 110],
      ['End', 300],
    ]) {
      await key(k)
      assert.equal(await cursor(), expected, k)
    }
    await key('g')
    await page.getByRole('spinbutton', { name: 'Jump to step' }).fill('88')
    await key('Enter')
    assert.equal(await cursor(), 88)
    await key('j')
    await page.waitForFunction(() => Number(document.querySelector('.step-label b').textContent) < 88)
    await key('k')
    const paused = await cursor()
    await key('?')
    await page.getByRole('dialog', { name: 'Keyboard shortcuts' }).waitFor()
    await key('End')
    await key('Escape')
    assert.equal(await cursor(), paused)
    await key('3')
    await key('ArrowDown')
    assert.equal(await page.getByLabel('Inspect tensor').inputValue(), '1')
    await key('1')
    await key('End')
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
    assert.equal(await tiles.count(), 9)
    assert.equal(await page.locator('[data-panel="accuracy"]').count(), 0)
    await page.getByLabel('Effective rank matrix').waitFor()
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
    await click('Panels')
    await picker.getByLabel('Panel category').selectOption('Selected')
    assert.equal(await enabled.count(), 9)
    assert.ok(
      await picker.evaluate(
        (el) => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth,
      ),
    )
    await click('Restore defaults')
    assert.equal(await enabled.count(), 6)
    await click('Apply')
    assert.equal(await tiles.count(), 6)
    await matches(1, 2)
    const lossHint = page.locator('[data-panel="objective"] .hint')
    await lossHint.focus()
    const tooltip = lossHint.getByRole('tooltip')
    const bounds = await tooltip.boundingBox()
    assert.ok(bounds && bounds.x >= 0 && bounds.x + bounds.width <= 375)
    await lossHint.press('Escape')
    assert.equal(await tooltip.isVisible(), false)
    await page.evaluate(() => window.scrollTo(0, 300))
    await page.locator('.mobile-nav').click()
    await click('Graph')
    await page.getByLabel('Gradient heatmap').waitFor()
    assert.equal(await page.evaluate(() => window.scrollY), 0)
    await page.locator('.mobile-nav').click()
    await click('Playground')
    await page.setViewportSize({ width: 1366, height: 840 })
    await matches(3, 2)
    await click('Reset layout')
    await matches(1, 1)
    await click('Jump to step')
    const jump = page.getByRole('spinbutton', { name: 'Jump to step' })
    await jump.fill('47')
    await jump.press('Enter')
    assert.equal(await page.locator('.step-label b').innerText(), '47')
    await click('Jump to step')
    await jump.fill('120')
    await jump.press('Escape')
    assert.equal(await page.locator('.step-label b').innerText(), '47')
    await click('Hide experiment pane')
    assert.equal(await page.locator('.experiment').isVisible(), false)
    await page.reload()
    await done()
    await page.getByTitle('Show experiment pane').click()
    const preset = page.getByLabel('Experiment preset', { exact: true })
    assert.equal(await page.locator('.datasets button').count(), 5)
    await click('Teacher')
    await click('Revert')
    assert.equal(await preset.inputValue(), 'Two moons · MLP')
    assert.ok((await preset.locator('optgroup[label="Standard"] option').count()) >= 12)
    await preset.selectOption('1D CNN')
    await page.locator('.run-title', { hasText: 'Run 02' }).waitFor()
    await done()
    assert.equal(await page.getByLabel('Model', { exact: true }).inputValue(), 'CNN')
    assert.equal(await page.getByLabel('Dataset', { exact: true }).inputValue(), 'XOR')
    assert.equal(await page.locator('.draft-note').count(), 0)
    await click('Browse experiment presets')
    assert.equal(await page.locator('.preset-intro h2').innerText(), '1D CNN')
    await click('Close')
    await page.getByLabel('Layer width', { exact: true }).fill('9')
    assert.equal(await preset.inputValue(), '')
    await click('Reset settings')
    assert.equal(await preset.inputValue(), 'Two moons · MLP')
    assert.match(await page.locator('.run-title').innerText(), /Run 02/)
    await click('Presets')
    await page.getByLabel('Search presets').fill('does not exist')
    await click('Clear search')
    await click('Edge of stability')
    await page.locator('.run-title', { hasText: 'Run 03' }).waitFor()
    await done()
    assert.equal(await page.getByLabel('Stability reference').inputValue(), 'With 2/η')
    await click('Presets')
    await page.getByLabel('Search presets').fill('two paths')
    assert.equal(await page.locator('.preset-intro h2').innerText(), 'Two paths, one gradient')
    await click('Run preset')
    await page.locator('.run-title', { hasText: 'Run 04' }).waitFor()
    await done()
    await click('Graph')
    await page.getByLabel('Gradient heatmap').waitFor()
    assert.equal(await page.locator('.tensor-title h2').textContent(), 'h')
    await click('Presets')
    await click('Preview Lost updates in BF16')
    await click('Preview sweep')
    assert.equal(await page.getByLabel('Sweep metric').inputValue(), 'Stalled updates')
    assert.equal(await page.locator('.heatmap button').count(), 12)
    assert.match(await page.locator('.sweeps h1').textContent(), /preview/)
    assert.equal(await page.locator('.trial-count').first().textContent(), '2 trials')
    await page.locator('.heatmap button').first().click()
    assert.equal(await page.locator('.sweep-results tbody tr').count(), 2)
    assert.match(await page.locator('.result-header h3').textContent(), /Learning rate/)
    await click('Clear selection')
    await page.locator('.sweep-side .primary').click()
    const previous = page.locator('.sweeps .page-head p', {
      hasText: '24 / 24 complete · 0 diverged · 0 errors',
    })
    await previous.waitFor({ timeout: 60000 })
    await page.getByLabel('Sort trials').selectOption('Lowest validation loss')
    const losses = await page
      .locator('.sweep-results tbody tr')
      .evaluateAll((rows) => rows.map((r) => Number(r.cells[r.cells.length - 5].textContent)))
    assert.deepEqual(
      losses,
      [...losses].sort((a, b) => a - b),
    )
    await click('Presets')
    await click('Preview Can a line solve XOR?')
    await click('Preview sweep')
    assert.match(await page.locator('.sweeps .page-head p').textContent(), /9 configurations/)
    assert.equal(await page.getByLabel('Sweep metric').inputValue(), 'Accuracy')
    await click('Show last sweep')
    await previous.waitFor()
    await page.setViewportSize({ width: 375, height: 760 })
    await click('Presets')
    await click('Preview Attention in two dimensions')
    await click('Load settings')
    assert.equal(await page.getByLabel('Model', { exact: true }).inputValue(), 'Transformer')
    assert.equal(await preset.inputValue(), 'Attention in two dimensions')
    assert.match(await page.locator('.run-title').innerText(), /Run 04/)
    await preset.selectOption('Logistic regression')
    await page.locator('.run-title', { hasText: 'Run 05' }).waitFor()
    await done()
    assert.equal(await preset.isVisible(), false)
    await click('Edit experiment')
    assert.equal(await page.getByLabel('Model', { exact: true }).inputValue(), 'Linear')
    await click('Close controls')
    assert.equal(await preset.isVisible(), false)
    await click('Edit experiment')
    await page.keyboard.press('Escape')
    assert.equal(await preset.isVisible(), false)
    assert.match(await page.locator('.run-title').innerText(), /Run 05/)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.setViewportSize({ width: 1366, height: 840 })
    await preset.selectOption('Residual MLP')
    await page.locator('.run-title', { hasText: 'Run 06' }).waitFor()
    await done()
    assert.equal(await page.getByLabel('Gradient grouping').inputValue(), 'By layer')
    await click('History')
    await page.getByLabel('Search runs').fill('residual')
    assert.equal(await page.locator('.runs button').count(), 1)
    assert.match(await page.locator('.runs [aria-current]').innerText(), /Run 06/)
    await page.getByLabel('Search runs').fill('')
    await page.getByLabel('Sort runs').selectOption('Highest accuracy')
    const accuracy = await page
      .locator('.runs button .run-score:last-of-type b')
      .evaluateAll((items) => items.map((b) => parseFloat(b.textContent)))
    assert.equal(accuracy.length, 6)
    assert.deepEqual(
      accuracy,
      [...accuracy].sort((a, b) => b - a),
    )
    await click('Playground')
    await key('p')
    await page.getByLabel('Preset topic').selectOption('Spike timing')
    await click('CIFAR-10 · Move one parameter')
    await page.locator('.run-title', { hasText: 'Run 07' }).waitFor()
    await done()
    await page.locator('.image-grid canvas').first().waitFor()
    assert.equal(await page.locator('.image-grid canvas').count(), 10)
    await click('Timing lab')
    await click('Test shifts')
    const results = page.locator('.timing-lab tbody tr')
    await results.first().waitFor()
    assert.equal(await results.count(), 5)
    assert.equal(await page.locator('.timing-lab tbody .exact').count(), 4)
    const level = page.getByLabel('Rise threshold')
    await level.selectOption('20%')
    assert.equal(await results.first().locator('td').nth(1).innerText(), 'No hit')
    await level.selectOption('10%')
    assert.equal(await results.first().locator('td').nth(1).innerText(), '276')
    await page.getByLabel('Intervention', { exact: true }).selectOption('Matched control')
    await click('Test shifts')
    await results.first().waitFor()
    assert.deepEqual(
      await page.locator('.timing-lab tbody td:nth-child(3)').allTextContents(),
      Array(5).fill('0'),
    )
    await click('Close')
    await click('Teacher')
    assert.equal(await page.getByTitle('Objective and schedule').innerText(), 'Cross-entropy')
    await preset.selectOption('Can we cancel the oscillation?')
    await page.locator('.run-title', { hasText: 'Run 08' }).waitFor()
    await done()
    await click('Timing lab')
    await click('Test controls')
    await results.first().waitFor()
    assert.deepEqual(await page.locator('.timing-lab tbody td:first-child').allTextContents(), [
      'Untreated',
      'Cancel',
      'Half step',
    ])
    await click('Close')
    await page.getByLabel('Steps', { exact: true }).fill('76')
    await key('Escape')
    await key('Control+Enter')
    await page.locator('.run-title', { hasText: 'Run 09' }).waitFor()
    await done()
    await key('t')
    await page.getByLabel('Additional steps').fill('44')
    await click('Continue training')
    await done()
    await page.locator('.step-label b', { hasText: '120' }).waitFor()
    await click('Timing lab')
    assert.deepEqual(await page.locator('.timing-lab .lab-numbers b').allTextContents(), [
      '78',
      '86',
      '88',
      '88',
    ])
    await click('Close')
    await page.goto(url + '#gaussian-dip')
    await page.reload()
    await done()
    assert.equal(await preset.inputValue(), 'Gaussian Dip · Spirals')
    const slider = page.getByLabel('Preview depth')
    const slope = page.locator('[data-panel="dip-slope"] .readings strong')
    assert.equal(await slider.inputValue(), '12')
    assert.deepEqual(await slope.allTextContents(), ['0.9241', '0.8660'])
    await slider.press('Home')
    assert.deepEqual(await slope.allTextContents(), ['0.8660', '0.8660'])
    await slider.press('End')
    assert.deepEqual(await slope.allTextContents(), ['0.9719', '0.8660'])
    assert.equal(await page.getByLabel('Hidden layers', { exact: true }).inputValue(), '12')
    await click('Reset preview')
    await click('Run setup')
    await page.getByText(/Gaussian Dip · α = 0.146054/).waitFor()
    await page.locator('.setup-body summary').first().click()
    await page.locator('.tensor-equation').last().waitFor()
    assert.equal(await page.locator('.katex-error').count(), 0)
    await click('Close')
    await click('Preview sweep')
    assert.equal(await page.locator('.sweep-results tbody tr').count(), 12)
    assert.equal(await page.locator('.heatmap button').count(), 6)
    for (const model of ['RNN', 'MLP']) {
      await page.goto(url + '#band-' + model.toLowerCase())
      await page.reload()
      await done()
      assert.equal(await preset.inputValue(), 'Band 0.75 · ' + model)
      const values = page.locator('[data-panel="band-output"] .readings strong')
      const slopes = page.locator('[data-panel="band-slope"] .readings strong')
      const memory = model === 'RNN'
      assert.equal(
        await page
          .getByRole('button', { name: memory ? 'Memory' : 'Shape', exact: true })
          .getAttribute('aria-pressed'),
        'true',
      )
      await click('Memory')
      assert.deepEqual(await values.allTextContents(), ['0.5000', '0.1187'])
      assert.deepEqual(await slopes.allTextContents(), ['1.0000', '0.0131'])
      await page.getByLabel('Initial state', { exact: true }).press('End')
      assert.equal((await values.allTextContents())[0], '0.7750')
      await click('Shape')
      assert.deepEqual(await values.allTextContents(), ['0.9951', '0.9640'])
      await click('Run setup')
      await page.getByText(/Band 0.75 passes inputs/).waitFor()
      await page.locator('.setup-body summary').first().click()
      await page.locator('.tensor-equation').last().waitFor()
      assert.equal(await page.locator('.katex-error').count(), 0)
      await click('Close')
      await click('Preview sweep')
      assert.equal(await page.locator('.sweep-results tbody tr').count(), 8)
      assert.equal(await page.locator('.heatmap button').count(), 4)
    }
    for (const activation of [
      'Rational Bend',
      'Damped Bend',
      'Moment Balance',
      'Centered Huber',
      'Centered Dip',
    ]) {
      await page.goto(url + '#' + activation.toLowerCase().replaceAll(' ', '-'))
      await page.reload()
      await done()
      assert.equal(await preset.inputValue(), activation + ' · Spirals')
      const values = page.locator('[data-panel="profile-output"] .readings strong')
      const deep = activation === 'Damped Bend'
      if (activation.endsWith('Bend')) {
        await click('Spread')
        const span = page.locator('[data-panel="profile-slope"] .readings strong')
        const widths = (await span.allTextContents()).map(Number)
        assert.equal(widths.length, 2)
        if (deep) assert.ok(widths[0] > 0 && widths[0] < widths[1])
      }
      await click('Signal')
      if (activation === 'Moment Balance') assert.equal((await values.allTextContents())[0], '1.8825')
      await page.getByLabel('Comparison activation').selectOption('Gaussian Dip')
      await page.getByLabel('Initial mean square').press('Home')
      await click('Shape')
      await page.getByLabel('Preview input').press('End')
      await slider.press(deep ? 'Home' : 'End')
      assert.equal(
        await page.getByLabel('Hidden layers', { exact: true }).inputValue(),
        deep ? '32' : '12',
      )
      await click('Reset preview')
      await click('Run setup')
      await page.locator('.setup-body summary').first().click()
      await page.locator('.tensor-equation').last().waitFor()
      assert.equal(await page.locator('.katex-error').count(), 0)
      await click('Close')
      await click('Preview sweep')
      assert.equal(
        await page.locator('.sweep-results tbody tr').count(),
        activation.endsWith('Bend') ? 24 : 16,
      )
    }
    assert.deepEqual(errors, [])
    console.log('Panel sizes, saved preferences, preset runs, sweep preview and mobile settings passed')
  } finally {
    await page.close()
  }
}
