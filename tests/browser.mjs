import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'
import { preview } from 'vite'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
const path =
  process.env.CHROME_BIN ||
  [
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ].find(existsSync)
const server = await preview({ preview: { port: 4188, host: '127.0.0.1', open: false } })
const url = server.resolvedUrls.local[0]
let browser
try {
  browser = await chromium.launch({
    executablePath: path,
    chromiumSandbox: process.getuid?.() !== 0,
    args: process.env.WEBRUN_VULKAN
      ? ['--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface']
      : [],
  })
  const p = await browser.newPage({ viewport: { width: 1366, height: 840 } })
  p.setDefaultTimeout(18000)
  const errors = []
  p.on('pageerror', (e) => errors.push(String(e)))
  p.on('requestfailed', (r) => {
    if (!r.failure()?.errorText.includes('ABORTED')) errors.push(r.url())
  })
  p.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text())
  })
  await p.goto(url)
  const click = (name) => p.getByRole('button', { name, exact: true }).first().click()
  const done = () => p.locator('.runbar .status', { hasText: 'Completed' }).waitFor()
  await done()
  await p.locator('.field canvas').waitFor()
  const canvas = p.locator('.field canvas')
  await p.waitForFunction(
    () => document.querySelector('.field canvas')?.width > 320 && !document.querySelector('.loading'),
  )
  const png = await canvas.screenshot()
  await click('First step')
  await p.waitForTimeout(260)
  assert.notDeepEqual(await canvas.screenshot(), png, 'surface must change')
  await click('Next step')
  assert.equal(await p.locator('.step-label b').textContent(), '1')
  await click('Graph')
  await p.getByLabel('Inspect tensor').selectOption('2')
  await p.getByLabel('Tensor signal').selectOption('Gradient')
  await p.locator('.tensorfield canvas').waitFor()
  await click('Raw values')
  assert.equal(await p.locator('.raw tbody tr').count(), 8)
  const tensorReady = p.waitForEvent('download')
  await p.getByTitle('Export tensor').click()
  const tensor = readFileSync(await (await tensorReady).path(), 'utf8')
    .trim()
    .split('\n')
  assert.equal(tensor.length, 65)
  assert.match(tensor[0], /Value,Gradient,Momentum,Second moment,Via #3/)
  for (const row of tensor.slice(1)) {
    const [, weight, gradient, , , edge] = row.split(',').map(Number)
    assert.ok(Number.isFinite(weight))
    assert.equal(gradient, edge)
  }
  await click('Playground')
  await click('Fork')
  await click('Fork & train')
  await p.getByText('Run 02', { exact: true }).first().waitFor()
  await done()
  assert.equal(await p.locator('.highlight').textContent(), 'Run 01')
  await click('History')
  assert.equal(await p.locator('.runs button').count(), 2)
  await click('Playground')
  await click('Experiment JSON')
  const json = p.getByRole('dialog').locator('textarea')
  const config = JSON.parse(await json.inputValue())
  await json.fill(JSON.stringify({ ...config, width: 0 }))
  await click('Apply')
  await p.locator('.dialog-footer .error').waitFor()
  await click('Close')
  await click('Sweeps')
  await click('Full')
  assert.match(await p.locator('.sweep-side .primary').textContent(), /2,304/)
  await p.getByTitle('Sweep JSON').click()
  const full = JSON.parse(await p.locator('dialog textarea').inputValue())
  await click('Close')
  await click('Pilot')
  assert.match(await p.locator('.sweep-side .primary').textContent(), /48/)
  await p.locator('.sweep-side .primary').click()
  await p.locator('.sweep-side .primary', { hasText: 'Pause' }).click()
  await p.locator('.sweep-side .primary', { hasText: 'Resume' }).click()
  await p.locator('.sweep-side .stop').click()
  await p.getByText('Continue previous sweep').waitFor()
  await click('Quick')
  await p.locator('.sweep-side .primary').click()
  await p.locator('.sweeps .page-head p', { hasText: '24 / 24 complete' }).waitFor({ timeout: 80000 })
  assert.match(await p.locator('.sweeps .page-head p').textContent(), /0 diverged · 0 errors/)
  await p.locator('.heatmap button').first().click()
  assert.equal(await p.locator('.table-wrap tbody tr').count(), 2)
  await p.getByLabel('Selected run metric').selectOption('Hessian λmax')
  await p.locator('.trace-panel svg[aria-label]').waitFor()
  await p.waitForTimeout(100)
  await p.reload()
  await done()
  await click('Sweeps')
  await click('Restore 24 saved runs')
  await p.locator('.sweeps .page-head p', { hasText: '24 / 24 complete' }).waitFor()
  const replay = p.locator('.table-wrap button').first()
  await replay.click()
  await p.locator('.run-title', { hasText: 'Run 02' }).waitFor()
  await done()
  await p.setViewportSize({ width: 375, height: 760 })
  await click('Edit experiment')
  await click('Circles')
  await p.locator('.sidewrap .primary').click()
  await p.locator('.run-title', { hasText: 'Run 03' }).waitFor()
  await done()
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  console.log('Playground, graph, fork, history, sweep, persistence and mobile checks passed')
  const file = readdirSync('dist/assets').find((x) => x.startsWith('worker-'))
  const gpu = await p.evaluate(async () => !!(await navigator.gpu?.requestAdapter()))
  const run = async (configs) =>
    p.evaluate(
      ({ configs, file }) =>
        new Promise((resolve, reject) => {
          const worker = new Worker(new URL('assets/' + file, location.href), { type: 'module' })
          const out = configs.map(() => [])
          worker.onerror = (e) => reject(Error(e.message))
          worker.onmessage = ({ data }) => {
            if (data.type === 'error') reject(Error(data.message))
            if (data.type === 'progress') out[data.id].push(...data.rows)
            if (data.type === 'end') {
              worker.terminate()
              resolve(out)
            }
          }
          worker.postMessage({ list: configs.map((c, id) => ({ id, c })), sweep: true })
        }),
      { configs, file },
    )
  const tiny = {
    ...config,
    backend: 'WASM',
    width: 8,
    depth: 2,
    size: 64,
    batch: 16,
    steps: 12,
    probe: 6,
    probeSize: 48,
    iters: 5,
    valid: 6,
  }
  const list = ['MLP', 'Residual', 'Linear', 'Deep linear', 'CNN', 'Transformer', 'Custom'].map(
    (model) => ({ ...tiny, model }),
  )
  for (const precision of ['FP64', 'BF16', 'FP16', 'FP8 E4M3', 'FP8 E5M2', 'INT8'])
    list.push({ ...tiny, precision })
  list.push({
    ...tiny,
    loss: 'Custom',
    model: 'Custom',
    optimizer: 'Custom',
    graph: 'h = tanh(dense(x, 5))\nout = dense(add(h, sin(h)), 1)',
  })
  list.push(
    {
      ...tiny,
      optimizer: 'RMSProp',
      schedule: 'Cosine',
      actFormat: 'FP16',
      gradFormat: 'BF16',
      probeFormat: 'FP64',
    },
    { ...tiny, optimizer: 'AdaGrad', schedule: 'Linear' },
  )
  const logs = await run(list)
  for (const rows of logs) {
    assert.equal(rows.length, 13)
    assert.ok(rows.every((r) => Number.isFinite(r.loss) && Number.isFinite(r.grad)))
    assert.ok(Number.isFinite(rows[12].lambda))
  }
  const [withoutProbes] = await run([{ ...tiny, probe: 0, probeSize: 0 }])
  for (const t of [0, 1, 6, 12]) {
    assert.equal(withoutProbes[t].loss, logs[0][t].loss)
    assert.deepEqual(withoutProbes[t].layers, logs[0][t].layers)
  }
  console.log('All model families, numeric profiles and graph expressions ran')
  if (gpu) {
    const configs = []
    for (const optimizer of ['SGD', 'AdamW'])
      for (const precision of ['FP32', 'BF16'])
        for (const seed of [3, 8])
          configs.push({ ...tiny, optimizer, precision, seed, width: 11, lr: seed === 3 ? 0.03 : 0.008 })
    const cpu = await run(configs)
    const gpuRows = await run(configs.map((c) => ({ ...c, backend: 'WebGPU' })))
    for (let i = 0; i < cpu.length; i++)
      for (let j = 0; j <= tiny.steps; j++)
        for (const key of ['loss', 'grad', 'weight']) {
          const a = cpu[i][j][key],
            b = gpuRows[i][j][key]
          assert.ok(
            Math.abs(a - b) < (configs[i].precision === 'FP32' ? 1e-4 : 0.04),
            `lane ${i}, step ${j}: ${key} CPU ${a}, GPU ${b}`,
          )
        }
    console.log('Batched WebGPU and scalar WASM agree within tolerance for SGD and AdamW')
  } else {
    assert.ok(!process.env.WEBRUN_VULKAN, 'WebGPU requested, no adapter')
    console.log('No GPU adapter, tested WASM fallback')
  }
  if (process.env.WEBRUN_MATRIX) {
    const short = { ...full.config, steps: 1, size: 16, batch: 8, probe: 0, probeSize: 0 }
    let matrix = [short]
    for (const [k, vs] of Object.entries(full.axes))
      matrix = matrix.flatMap((c) => vs.map((v) => ({ ...c, [k]: v })))
    assert.equal(matrix.length, 2304)
    const results = await run(matrix)
    for (const rows of results) {
      assert.equal(rows.length, 2)
      assert.ok(Number.isFinite(rows[1].val))
    }
    console.log('Full matrix completed one short step per configuration')
    const large = await run(
      [1024, 3072].map((width) => ({ ...short, depth: 2, width, backend: 'WASM', batch: 2 })),
    )
    for (const rows of large) assert.ok(Number.isFinite(rows[1].val))
    console.log('Both million-parameter WASM models completed one short step')
  }
  if (process.env.WEBRUN_PILOT) {
    await p.setViewportSize({ width: 1366, height: 840 })
    await click('Sweeps')
    await click('Pilot')
    await p.locator('.sweep-side .primary').click()
    const progress = p.locator('.sweeps .page-head p')
    let last = ''
    for (let tries = 0; tries < 1800; tries++) {
      const message = await progress.textContent()
      if (message !== last) console.log(message)
      last = message
      if (message.startsWith('48 / 48')) break
      await p.waitForTimeout(1000)
    }
    assert.match(last, /48 \/ 48 complete · 0 diverged · 0 errors/)
    const exportReady = p.waitForEvent('download')
    await click('Export CSV')
    await (await exportReady).saveAs(process.env.WEBRUN_PILOT)
    console.log('Saved full-length pilot results')
  }
  assert.deepEqual(errors, [])
} finally {
  await browser?.close()
  server.httpServer.close()
}
