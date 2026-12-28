// Run the same ordered matrix twice without storing thousands of DOM rows.
// FAST shortens training and sampling while retaining every sweep combination.
import { chromium } from 'playwright-core'
import { preview } from 'vite'
import { readdirSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const server = await preview({ preview: { port: 4254, host: '127.0.0.1', open: false } })
const fast = !!process.env.FAST
const preset = process.env.PRESET || 'Full'
const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN || '/usr/bin/google-chrome',
  chromiumSandbox: process.getuid?.() !== 0,
  args: process.env.WEBRUN_VULKAN
    ? ['--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface']
    : [],
})
try {
  const p = await browser.newPage({ viewport: { width: 1400, height: 900 } })
  p.on('console', (msg) => console.log(msg.text()))
  await p.goto(server.resolvedUrls.local[0])
  await p.locator('.runbar .status', { hasText: 'Completed' }).waitFor()
  await p.getByRole('button', { name: 'Sweeps', exact: true }).click()
  await p.getByRole('button', { name: preset, exact: true }).click()
  await p.getByTitle('Sweep JSON').click()
  const input = JSON.parse(await p.locator('dialog textarea').inputValue())
  const file = readdirSync('dist/assets').find((x) => x.startsWith('worker-'))
  const runs = await p.evaluate(
    async ({ file, input, fast, backend }) => {
      const base = {
        ...input.config,
        backend,
        ...(fast ? { steps: 3, size: 32, batch: 16, probeSize: 32, iters: 4 } : {}),
      }
      let queue = [base]
      for (const [k, vs] of Object.entries(input.axes))
        queue = queue.flatMap((c) => vs.map((v) => ({ ...c, [k]: v })))
      const reports = []
      const actual = []
      for (const probes of [false, true]) {
        const results = {
          count: 0,
          diverged: 0,
          seconds: 0,
          byBackend: {},
          curvature: {},
          maxLanes: 0,
          maxThreads: 0,
          maxLossDelta: 0,
          nonfiniteProbes: 0,
        }
        const t0 = performance.now()
        const w = new Worker(new URL('assets/' + file, location.href), { type: 'module' })
        await new Promise((resolve, reject) => {
          w.onerror = (e) => reject(Error(e.message))
          w.onmessage = ({ data: d }) => {
            if (d.type === 'error') reject(Error(d.message))
            if (d.type === 'end') resolve()
            if (d.type === 'progress' && d.done) {
              const last = d.rows.at(-1)
              if (d.divergent) results.diverged++
              if (probes && !d.divergent && !Number.isFinite(last.lambda)) results.nonfiniteProbes++
              const k = d.profile.probePath
              results.curvature[k] = (results.curvature[k] || 0) + 1
              results.byBackend[d.path] = (results.byBackend[d.path] || 0) + 1
              results.maxThreads = Math.max(results.maxThreads, d.profile.threads)
              results.maxLanes = Math.max(results.maxLanes, d.profile.lanes)
              if (!probes) actual[d.id] = { path: d.path, loss: last.loss }
              else if (
                actual[d.id].path === d.path &&
                Number.isFinite(last.loss) &&
                Number.isFinite(actual[d.id].loss)
              )
                results.maxLossDelta = Math.max(
                  results.maxLossDelta,
                  Math.abs(last.loss - actual[d.id].loss),
                )
              if (++results.count % 128 === 0)
                console.log(
                  (probes ? 'on' : 'off') +
                    ' ' +
                    results.count +
                    ' ' +
                    Math.round((performance.now() - t0) / 1000) +
                    ' s',
                )
            }
          }
          w.postMessage({
            sweep: true,
            list: queue.map((c, id) => ({ id, c: { ...c, probe: probes ? c.probe : 0 } })),
          })
        })
        w.terminate()
        results.seconds = (performance.now() - t0) / 1000
        console.log(JSON.stringify(results))
        reports.push(results)
      }
      return { steps: base.steps, size: base.size, batch: base.batch, iters: base.iters, reports }
    },
    { file, input, fast, backend: process.env.BACKEND || 'Auto' },
  )
  const output = { preset, fast, chrome: browser.version(), ...runs }
  if (process.env.RESULT) writeFileSync(process.env.RESULT, JSON.stringify(output, null, 2) + '\n')
  for (const r of output.reports) {
    if (preset === 'Full') assert.equal(r.count, 2304)
    assert.equal(r.nonfiniteProbes, 0)
  }
} finally {
  await browser.close()
  server.httpServer.close()
}
