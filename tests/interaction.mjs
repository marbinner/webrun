// Measure the latency from a pointer event to the corresponding chart label.
// Uses the production bundle and the same 10,000 recorded steps for each move.
import { chromium } from 'playwright-core'
import { preview } from 'vite'
import assert from 'node:assert/strict'

const server = await preview({
  preview: { port: 4258, host: '127.0.0.1', open: false },
  build: { outDir: process.env.WEBRUN_DIST || 'dist' },
})
let browser
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN || '/usr/bin/google-chrome',
    chromiumSandbox: process.getuid?.() !== 0,
  })
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  const click = (name) => page.getByRole('button', { name, exact: true }).first().click()
  const done = () => page.locator('.runbar .status', { hasText: 'Completed' }).waitFor()
  await page.goto(server.resolvedUrls.local[0])
  await done()
  // Use the same chart dimensions as the original pre-compact benchmark.
  const density = page.getByRole('button', { name: 'Compact panels' })
  if ((await density.getAttribute('aria-pressed')) === 'true') await density.click()
  await click('Experiment JSON')
  const textarea = page.locator('dialog textarea')
  const setup = {
    ...JSON.parse(await textarea.inputValue()),
    width: 4,
    depth: 1,
    size: 32,
    batch: 16,
    steps: 10000,
    valid: 50,
    probe: 0,
    probeSize: 0,
    backend: 'WASM',
    record: 'Full',
  }
  await textarea.fill(JSON.stringify(setup))
  await click('Apply')
  await page.locator('.sidebar .primary').first().click()
  await page.locator('.step-label b', { hasText: '10000' }).waitFor()
  await done()
  await page.waitForTimeout(400)
  const timings = await page
    .locator('.dashboard .plot')
    .first()
    .evaluate(async (plot) => {
      const values = []
      const rect = plot.getBoundingClientRect()
      function step(i) {
        return new Promise((resolve, reject) => {
          const previous = plot.querySelector('.hoverstep')?.textContent
          const observer = new MutationObserver(() => {
            const label = plot.querySelector('.hoverstep')?.textContent
            if (!label || label === previous) return
            values.push(performance.now() - start)
            clearTimeout(timeout)
            observer.disconnect()
            resolve()
          })
          const timeout = setTimeout(() => reject(Error('Chart did not respond')), 5000)
          observer.observe(plot, { subtree: true, childList: true, characterData: true })
          const start = performance.now()
          plot.dispatchEvent(
            new PointerEvent('pointermove', {
              bubbles: true,
              clientX: rect.left + 50 + (i * (rect.width - 80)) / 50,
            }),
          )
        })
      }
      for (let i = 0; i < 45; i++) {
        await new Promise(requestAnimationFrame)
        await step(i)
      }
      return values.slice(5).sort((a, b) => a - b)
    })
  assert.equal(timings.length, 40)
  console.log(
    JSON.stringify({
      chrome: browser.version(),
      steps: setup.steps,
      samples: timings.length,
      medianMs: (timings[19] + timings[20]) / 2,
      p95Ms: timings[37],
    }),
  )
} finally {
  await browser?.close()
  server.httpServer.close()
}
