// Use two static builds so both the JavaScript and WASM come from their own
// revision. Alternate which build goes first to reduce timing bias.
import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'
import { chromium } from 'playwright-core'
import { preview } from 'vite'

const before = process.env.WEBRUN_BASELINE
if (!before) throw Error('Set WEBRUN_BASELINE to the previous build directory')
const servers = []
let browser
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN || '/usr/bin/google-chrome',
    chromiumSandbox: process.getuid?.() !== 0,
    args: process.env.WEBRUN_VULKAN
      ? ['--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface']
      : [],
  })
  const builds = []
  for (const outDir of [before, 'dist']) {
    const server = await preview({
      build: { outDir },
      preview: { port: 4260 + servers.length, host: '127.0.0.1', open: false },
    })
    servers.push(server)
    const page = await browser.newPage()
    await page.goto(server.resolvedUrls.local[0])
    await page.locator('.runbar .status', { hasText: 'Completed' }).waitFor()
    const file = readdirSync(outDir + '/assets').find((f) => f.startsWith('worker-'))
    builds.push({ page, file })
  }
  const gpu = await builds[1].page.evaluate(async () => !!(await navigator.gpu?.requestAdapter()))
  if (process.env.WEBRUN_VULKAN) assert.ok(gpu, 'WebGPU adapter required')
  const rows = []
  const rounds = 4
  for (const backend of gpu ? ['WASM', 'WebGPU'] : ['WASM']) {
    for (const probe of [0, 4]) {
      const times = [[], []]
      let reference
      for (let round = 0; round < rounds; round++) {
        for (const index of round % 2 ? [1, 0] : [0, 1]) {
          const { page, file } = builds[index]
          await page.bringToFront()
          const result = await page.evaluate(
            async ({ file, backend, probe }) => {
              const list = Array.from({ length: 96 }, (_, id) => ({
                id,
                c: {
                  backend,
                  probe,
                  optimizer: 'SGD',
                  momentum: 0,
                  lr: 0.01,
                  steps: 8,
                  size: 64,
                  batch: 32,
                  probeSize: 32,
                  valid: 4,
                  iters: 4,
                  dataset: ['Moons', 'Circles', 'Spirals'][id % 3],
                  precision: id % 2 ? 'BF16' : 'FP32',
                  width: id < 48 ? 16 : 96,
                  depth: 2,
                  seed: id,
                },
              }))
              const output = []
              const begin = performance.now()
              const worker = new Worker(new URL('assets/' + file, location.href), { type: 'module' })
              try {
                return await new Promise((resolve, reject) => {
                  worker.onerror = (e) => reject(Error(e.message))
                  worker.onmessage = ({ data: d }) => {
                    if (d.type === 'error') reject(Error(d.message))
                    if (d.type === 'progress' && d.done) {
                      if (d.divergent) reject(Error('Diverged at run ' + d.id))
                      output[d.id] = d.rows
                    }
                    if (d.type === 'end') resolve({ ms: performance.now() - begin, output })
                  }
                  worker.postMessage({ list, sweep: true })
                })
              } finally {
                worker.terminate()
              }
            },
            { file, backend, probe },
          )
          assert.equal(result.output.filter((r) => r?.length === 9).length, 96)
          reference ??= result.output
          assert.deepEqual(result.output, reference)
          times[index].push(Math.round(result.ms * 10) / 10)
        }
      }
      const median = (arr) => {
        const sorted = arr.slice().sort((a, b) => a - b)
        return Math.round(5 * (sorted[1] + sorted[2])) / 10
      }
      rows.push({ backend, probe, before: times[0], after: times[1], medianMs: times.map(median) })
    }
  }
  console.log(JSON.stringify({ chrome: browser.version(), runs: 96, steps: 8, rounds, rows }, null, 2))
} finally {
  await browser?.close()
  for (const server of servers) server.httpServer.close()
}
