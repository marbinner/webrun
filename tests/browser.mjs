import { checkReplay } from './replay.mjs'
import { checkWorkspace } from './workspace.mjs'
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
  assert.equal(await p.locator('.dashboard .board-tile').count(), 6)
  const density = p.getByRole('button', { name: 'Compact panels' })
  const checkGrid = (expected) =>
    p.waitForFunction((count) => {
      const area = document.querySelector('.dashboard').getBoundingClientRect()
      const visible = [...document.querySelectorAll('.dashboard .panel')].filter((panel) => {
        const r = panel.getBoundingClientRect()
        return (
          r.top >= area.top && r.bottom <= area.bottom && r.left >= area.left && r.right <= area.right
        )
      })
      return (
        visible.length === count &&
        visible.every((panel) => {
          const title = panel.querySelector('h3')
          const chart = panel.querySelector('.field canvas, .plot svg')
          return title.scrollHeight <= title.clientHeight && chart?.getBoundingClientRect().height > 70
        })
      )
    }, expected)
  assert.equal(await density.getAttribute('aria-pressed'), 'true')
  await checkGrid(6)
  await click('Panels')
  for (const name of [
    'Stable rank',
    'Descent alignment',
    'Learning rate',
    'Relative gradient',
    'Stalled updates',
    'Lanczos residual',
    'Parameter norm',
  ]) {
    await p.getByRole('checkbox', { name, exact: true }).check()
  }
  await click('Apply')
  assert.equal(await p.locator('.dashboard .board-tile').count(), 13)
  await checkGrid(9)
  await density.click()
  assert.equal(await density.getAttribute('aria-pressed'), 'false')
  await checkGrid(4)
  await density.click()
  await p.setViewportSize({ width: 1280, height: 720 })
  await checkGrid(9)
  await p.setViewportSize({ width: 1920, height: 1080 })
  await checkGrid(13)
  await p.setViewportSize({ width: 1366, height: 840 })
  await click('Run setup')
  await p.locator('.setup-body .katex').first().waitFor()
  await p.locator('.setup-body summary').first().click()
  await p.locator('.tensor-equation').last().waitFor()
  assert.equal(await p.locator('.tensor-equation').count(), 18)
  assert.equal(await p.locator('.katex-error').count(), 0)
  await click('Pin setup')
  await p.locator('.setup-dock .equation').first().waitFor()
  await checkGrid(9)
  await click('Unpin setup')
  await click('Collapse Gradient norm')
  assert.equal(await p.locator('.dashboard .collapsed').count(), 1)
  await click('Open Gradient norm')
  await click('Expand Loss')
  await p.locator('.panel.enlarged').waitFor()
  assert.ok((await p.locator('.panel.enlarged').boundingBox()).height > 500)
  await p.keyboard.press('Escape')
  await p.getByLabel('Move Decision boundary').dragTo(p.getByLabel('Move Loss'))
  const firstPanel = () => p.locator('.dashboard .board-tile').first().getAttribute('data-panel')
  assert.equal(await firstPanel(), 'objective')
  await p.getByLabel('Move Loss').press('ArrowRight')
  assert.equal(await firstPanel(), 'boundary')
  await density.click()
  await checkGrid(4)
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
  const coloring = p.getByLabel('Graph coloring')
  const valueMap = p.getByLabel('Value heatmap')
  const gradientMap = p.getByLabel('Gradient heatmap')
  await gradientMap.waitFor()
  assert.equal(await coloring.inputValue(), 'Value & gradient RMS')
  assert.equal(await p.locator('.tensor-node .node-value').count(), 18)
  assert.equal(await p.locator('.tensor-node .node-gradient').count(), 18)
  assert.equal(await p.locator('.layer-band').count(), 3)
  assert.equal(await p.locator('.graph-legend [data-role]').count(), 6)
  const jump = p.getByLabel('Inspect tensor')
  await click('Go to Dense 1 #3')
  await p.locator('.tensor-title h2', { hasText: 'Dense 1' }).waitFor()
  assert.equal(await p.locator('.graph-wires > path.incoming').count(), 2)
  await click('Go to W1 #2')
  assert.equal(await jump.inputValue(), '2')
  await click('Next tensor')
  assert.equal(await jump.inputValue(), '3')
  const detail = p.getByLabel('Graph detail')
  await detail.selectOption('Layers')
  assert.equal(await p.locator('.tensor-node').count(), 7)
  assert.equal(await jump.inputValue(), '6')
  await jump.selectOption('17')
  await p.locator('.tensor-title h2', { hasText: 'Mean loss' }).waitFor()
  assert.equal(await p.locator('.tensor-node[aria-pressed=true]').getAttribute('data-role'), 'Loss')
  await jump.selectOption('2')
  assert.equal(await detail.inputValue(), 'Tensors')
  await coloring.selectOption('Gradient RMS')
  assert.equal(await p.locator('.node-value').count(), 0)
  await coloring.selectOption('Value & gradient RMS')
  await p.locator('.tensor-title h2', { hasText: 'W1' }).waitFor()
  await valueMap.waitFor()
  const index = p.getByLabel('Flat tensor index')
  const readings = p.locator('.signal-reading')
  await gradientMap.click({ position: { x: 2, y: 100 } })
  assert.equal(await index.inputValue(), '32')
  assert.equal(await p.getByLabel('Tensor signal').inputValue(), 'Gradient')
  const entries = await readings.evaluateAll((buttons) => buttons.map((b) => b.title))
  assert.deepEqual(
    await p.locator('.tensorfield > div').evaluateAll((markers) => markers.map((m) => m.style.top)),
    ['75%', '75%'],
  )
  await click('Next step')
  await p.locator('.tensor-body .mono', { hasText: 'step 2' }).waitFor()
  assert.notDeepEqual(await readings.evaluateAll((buttons) => buttons.map((b) => b.title)), entries)
  await click('Previous step')
  await p.locator('.tensor-body .mono', { hasText: 'step 1' }).waitFor()
  assert.deepEqual(await readings.evaluateAll((buttons) => buttons.map((b) => b.title)), entries)
  await p.getByTitle('Show only gradient').click()
  assert.equal(await valueMap.count(), 0)
  await p.getByTitle('Show value and gradient').click()
  await valueMap.waitFor()
  await index.fill('0')
  await click('Raw values')
  assert.equal(await p.locator('.raw tbody tr').count(), 8)
  const tensorReady = p.waitForEvent('download')
  await p.getByTitle('Export tensor').click()
  const tensor = readFileSync(await (await tensorReady).path(), 'utf8')
    .trim()
    .split('\n')
  assert.equal(tensor.length, 65)
  assert.match(tensor[0], /Value,Gradient,Momentum,Second moment,Via #3/)
  assert.deepEqual(
    entries.map((title) => Number(title.split(' = ')[1])),
    tensor[33].split(',').slice(1, 3).map(Number),
  )
  for (const row of tensor.slice(1)) {
    const [, weight, gradient, , , edge] = row.split(',').map(Number)
    assert.ok(Number.isFinite(weight))
    assert.equal(gradient, edge)
  }
  await click('Track entry')
  await click('Pin chart')
  await p.locator('.metric-item svg[aria-label] path[stroke-width]').first().waitFor()
  const grid = await p.locator('.metric-grid').boundingBox()
  const solo = await p.locator('.metric-grid .panel').boundingBox()
  assert.ok(Math.abs(grid.width - solo.width) < 2)
  await click('Add metric')
  await p.getByLabel('Metric formula').fill('norm(not_a_tensor)')
  await click('Pin chart')
  await p.getByRole('dialog').locator('.error').waitFor()
  await click('Gradient distribution')
  await click('Pin chart')
  await p.getByText('P10', { exact: false }).first().waitFor()
  const metricsReady = p.waitForEvent('download')
  await p.getByTitle('Export metrics').click()
  const metrics = readFileSync(await (await metricsReady).path(), 'utf8')
    .trim()
    .split('\n')
  assert.equal(metrics.length, 62)
  assert.match(metrics[0], /at\(grad\(W1\), 0\)/)
  for (const row of metrics.slice(1)) {
    const values = row.split(',').map(Number)
    assert.equal(values.length, 6)
    assert.ok(values.every(Number.isFinite))
    assert.ok(values[4] <= values[3] && values[3] <= values[5])
  }
  await p.locator('.metric-item .fold').first().click()
  assert.equal(await p.locator('.metric-grid .collapsed').count(), 1)
  const openMetric = p.locator('.metric-grid .board-tile:not(.collapsed) .panel')
  const originalHeight = (await openMetric.boundingBox()).height
  await density.click()
  assert.ok((await openMetric.boundingBox()).height < originalHeight)
  assert.equal(await p.locator('.metric-grid .collapsed').count(), 1)
  const compactMetric = await openMetric.boundingBox()
  await openMetric.locator('.panel-size').click()
  await click('2 × 2')
  const resized = await openMetric.boundingBox()
  assert.ok(resized.width > 2 * compactMetric.width && resized.height > 2 * compactMetric.height)
  await openMetric.locator('.panel-size').click()
  await click('1 × 1')
  await click('Performance')
  await click('Run benchmark')
  await p.locator('.perf .table-wrap tbody tr').nth(1).waitFor()
  await p.getByRole('button', { name: 'Run benchmark', exact: true }).waitFor({ timeout: 60000 })
  assert.ok((await p.locator('.timing-row').count()) >= 5)
  await click('Device settings')
  await p.getByRole('dialog').getByLabel('Precision', { exact: true }).selectOption('BF16 + master')
  await p.getByText('Accumulate updates', { exact: false }).first().waitFor()
  await click('Close')
  await click('Playground')
  await click('Fork')
  await click('Fork & train')
  await p.getByText('Run 02', { exact: true }).first().waitFor()
  await done()
  assert.equal(await p.locator('.highlight').textContent(), 'Run 01')
  await click('Metrics')
  await p.getByLabel('Compare metrics').selectOption('Difference')
  await p.locator('.metric-item svg[aria-label] path[stroke-width]').first().waitFor()
  assert.equal(await p.locator('.metric-grid .collapsed').count(), 1)
  await click('Open all')
  await click('History')
  assert.equal(await p.locator('.runs button').count(), 2)
  await click('Playground')
  await click('First step')
  await click('Train more')
  await p.getByLabel('Additional steps').fill('0')
  assert.ok(await p.getByRole('button', { name: 'Continue training' }).isDisabled())
  await p.getByLabel('Additional steps').fill('9')
  await click('Continue training')
  await p.locator('.step-label b', { hasText: '309' }).waitFor()
  await done()
  await click('Run setup')
  const setupReady = p.waitForEvent('download')
  await p.getByTitle('Export setup JSON').click()
  const setup = JSON.parse(readFileSync(await (await setupReady).path(), 'utf8'))
  assert.deepEqual(
    setup.phases.map((s) => [s.start, s.stop]),
    [
      [0, 1],
      [1, 300],
      [300, 309],
    ],
  )
  await click('Close')
  const exportRun = async () => {
    const ready = p.waitForEvent('download')
    await p.getByTitle('Export run CSV').click()
    return readFileSync(await (await ready).path(), 'utf8')
  }
  const continued = await exportRun()
  assert.equal(continued.match(/^2,"Completed"/gm).length, 310)
  await click('Collapse Parameter norm')
  await click('Experiment JSON')
  const json = p.getByRole('dialog').locator('textarea')
  const config = JSON.parse(await json.inputValue())
  await json.fill(JSON.stringify({ ...config, width: 0 }))
  await click('Apply')
  await p.locator('.dialog-footer .error').waitFor()
  await click('Close')
  await click('Sweeps')
  await click('Compare precision · 40 trials')
  assert.match(await p.locator('.sweep-side .primary').textContent(), /40/)
  await p.getByLabel('Sweep metric').selectOption('Paired Δ loss')
  await p.getByLabel('Compare precision', { exact: true }).selectOption('BF16 + master')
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
  assert.equal(await density.getAttribute('aria-pressed'), 'true')
  await click('Sweeps')
  await click('Restore 24 saved runs')
  await p.locator('.sweeps .page-head p', { hasText: '24 / 24 complete' }).waitFor()
  await p.getByTitle('Setup for trial 1', { exact: true }).click()
  await p.locator('.setup-body .equation').first().waitFor()
  await click('Close')
  const replay = p.locator('.table-wrap button').first()
  assert.match(await replay.innerText(), /Open/)
  await replay.click()
  await p.locator('.run-title', { hasText: 'Run 02' }).waitFor()
  await done()
  assert.equal(await p.locator('.dashboard .collapsed').count(), 1)
  await click('Open Parameter norm')
  await p.setViewportSize({ width: 375, height: 760 })
  await click('Edit experiment')
  await click('Circles')
  await p.locator('.sidewrap .primary').click()
  await p.locator('.run-title', { hasText: 'Run 03' }).waitFor()
  await done()
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await p.locator('.mobile-nav').click()
  await click('Metrics')
  await p.locator('.metric-item').first().waitFor()
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await p.locator('.mobile-nav').click()
  await click('Graph')
  await gradientMap.waitFor()
  assert.equal(await readings.count(), 2)
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  await p.setViewportSize({ width: 1366, height: 840 })
  await click('History')
  await click('Restore last run')
  await done()
  await click('Train more')
  await p.getByLabel('Additional steps').fill('3')
  await click('Continue training')
  await done()
  await p.locator('.step-label b', { hasText: '253' }).waitFor()
  console.log(
    'Metrics, precision, equations, layout, checkpoint continuation and profiler checks passed',
  )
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
  await checkReplay(p, tiny)
  const list = ['MLP', 'Residual', 'Linear', 'Deep linear', 'CNN', 'RNN', 'Transformer', 'Custom'].map(
    (model) => ({ ...tiny, model }),
  )
  for (const precision of [
    'FP64',
    'BF16 + master',
    'BF16 stochastic',
    'FP16 + master',
    'FP8 E4M3 + master',
    'FP8 E5M2 + master',
    'BF16',
    'FP16',
    'FP8 E4M3',
    'FP8 E5M2',
    'INT8',
  ])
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
  // Compare every byte of the final weights, optimizer buffers and optional masters.
  // Use irregular boundaries that do not coincide with validation or batch epochs.
  await p.evaluate(
    async ({ tiny, file, gpu }) => {
      async function train(c, start, stop = false) {
        const worker = new Worker(new URL('assets/' + file, location.href), { type: 'module' })
        try {
          return await new Promise((resolve, reject) => {
            worker.onerror = (e) => reject(Error(e.message))
            let end,
              first,
              cancelled = false
            worker.onmessage = ({ data: d }) => {
              if (d.type === 'error') reject(Error(d.message))
              if (d.type === 'progress') {
                if (stop && first == null) worker.postMessage({ type: 'stop' })
                if (d.cancelled) cancelled = true
                first ??= d.rows[0].t
                if (d.states.length) end = d.states.at(-1)
              }
              if (d.type === 'end') {
                if (first !== (start?.t ?? 0) || (stop ? !cancelled : end.t !== c.steps))
                  reject(Error('Unexpected step range'))
                resolve(end)
              }
            }
            worker.postMessage({ list: [{ id: 1, c }], sweep: false, start })
          })
        } finally {
          worker.terminate()
        }
      }
      for (const backend of gpu ? ['WASM', 'WebGPU'] : ['WASM']) {
        const long = {
          ...tiny,
          steps: 10000,
          probe: 0,
          valid: 51,
          width: 35,
          backend,
          precision: 'BF16 + master',
          record: 'Replay',
        }
        const stopped = await train(long, undefined, true)
        const more = { ...long, steps: stopped.t + 3 }
        const a = await train(more, stopped),
          b = await train(more)
        if (!a.buf.every((x, i) => x === b.buf[i])) throw Error('Stop and resume mismatch ' + backend)
        for (const precision of ['FP32', 'BF16 + master', 'BF16 stochastic']) {
          const c = {
            ...tiny,
            steps: 23,
            lr: 0.012,
            optimizer: 'AdamW',
            width: 35,
            backend,
            precision,
            record: 'Replay',
          }
          const end = await train(c)
          const start = await train({ ...c, steps: 7 })
          const continued = await train(c, start)
          const expected = new Uint8Array(end.buf.buffer),
            actual = new Uint8Array(continued.buf.buffer)
          if (actual.length !== expected.length || !actual.every((v, i) => v === expected[i]))
            throw Error('Checkpoint mismatch ' + backend + ' ' + precision)
        }
      }
    },
    { tiny, file, gpu },
  )
  console.log('Uninterrupted and resumed worker buffers match byte for byte')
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
    const image = {
      ...tiny,
      steps: 4,
      valid: 2,
      probe: 0,
      dataset: 'CIFAR-10',
      resolution: 'Quarter',
      optimizer: 'SGD',
      momentum: 0,
      lr: 0.02,
    }
    const images = [
      ...['Cross-entropy', 'MSE', 'Half-squared'].flatMap((loss) =>
        [3, 5].map((seed) => ({ ...image, loss, seed })),
      ),
      { ...image, dataset: 'MNIST', resolution: 'Native', model: 'Linear', lr: 0.01 },
    ]
    const wasmImages = await run(images)
    const gpuImages = await run(images.map((c) => ({ ...c, backend: 'WebGPU' })))
    for (const [i, rows] of wasmImages.entries()) {
      assert.equal(gpuImages[i].length, 5)
      for (const [t, row] of rows.entries()) {
        for (const key of ['grad', 'loss', 'weight', 'val', 'acc']) {
          if (row[key] === undefined) continue
          const actual = gpuImages[i][t][key]
          assert.ok(Math.abs(row[key] - actual) < 1e-3, ['image', i, t, key, row[key], actual].join(' '))
        }
      }
    }
    console.log('Ten-class image objectives agree on WebGPU and WASM')
    const configs = []
    for (const optimizer of ['SGD', 'AdamW'])
      for (const precision of ['FP32', 'BF16', 'BF16 + master', 'BF16 stochastic'])
        for (const seed of [3, 8])
          configs.push({
            ...tiny,
            optimizer,
            precision,
            seed,
            width: optimizer === 'AdamW' ? 35 : 11,
            lr: seed === 3 ? 0.03 : 0.008,
          })
    for (const activation of ['Tanh', 'ReLU', 'Sigmoid', 'Identity'])
      for (const loss of ['MSE', 'Cross-entropy'])
        for (const seed of [2, 3])
          configs.push({ ...tiny, seed, loss, activation, width: 19, batch: 17, depth: 3, lr: 0.004 })
    for (const width of [8, 35])
      configs.push({ ...tiny, activation: 'Band 0.75', width, depth: 3, lr: 0.004 })
    for (const activation of [
      'Rational Bend',
      'Damped Bend',
      'Moment Balance',
      'Centered Huber',
      'Centered Dip',
    ])
      for (const width of [8, 35])
        configs.push({ ...tiny, activation, init: 'Normal', width, depth: 5, lr: 0.001 })
    // Both dip variants, tiled and scalar. Use fan-in normal weights and
    // the two learning rates from the depth study.
    for (const activation of ['Gaussian Dip', 'Fixed Dip']) {
      const dip = { ...tiny, activation, init: 'Normal' }
      configs.push({ ...dip, width: 35, depth: 12, lr: 0.001 })
      configs.push({ ...dip, width: 8, depth: 32, lr: 0.0003 })
    }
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
    const separate = await run([{ ...configs[0], backend: 'WebGPU' }])
    for (let i = 0; i < configs.length; i++) {
      for (const step of [0, 6, 12]) {
        const a = cpu[i][step],
          b = gpuRows[i][step]
        assert.equal(b.probePath, 'WebGPU')
        const eps = step && configs[i].precision !== 'FP32' ? 0.06 : 0.001
        assert.ok(
          Math.abs(a.lambda - b.lambda) < eps * (1 + Math.abs(a.lambda)),
          'GPU lambda ' + [i, step, a.lambda, b.lambda, b.residual],
        )
      }
    }
    assert.deepEqual(separate[0], gpuRows[0])
    // A single WASM validation workspace services unlike GPU lanes.
    // Changing datasets, initialization and seeds must not leak between lanes.
    const mixed = [
      { ...tiny, model: 'Linear', depth: 1, dataset: 'Teacher', seed: 11 },
      { ...tiny, model: 'Linear', depth: 1, dataset: 'Spirals', dataSeed: 71, seed: 19, init: 'Normal' },
      { ...tiny, depth: 16, width: 4, seed: 4, probe: 0 },
      { ...tiny, depth: 2, width: 9, seed: 5, precision: 'BF16 + master', probeFormat: 'FP64' },
      {
        ...tiny,
        depth: 2,
        width: 9,
        seed: 9,
        dataset: 'XOR',
        precision: 'BF16 + master',
        probeFormat: 'FP64',
      },
    ].map((c) => ({ ...c, backend: 'WebGPU', steps: 3 }))
    const batch = await run(mixed)
    for (const [i, c] of mixed.entries()) {
      const [solo] = await run([c])
      assert.deepEqual(batch[i], solo)
    }
    const long = [
      {
        ...tiny,
        steps: 240,
        seed: 17,
        optimizer: 'SGD',
        momentum: 0.8,
        probe: 80,
        valid: 60,
        lr: 0.003,
      },
    ]
    const [longCPU] = await run(long)
    const [longGPU] = await run([{ ...long[0], backend: 'WebGPU' }])
    const [quiet] = await run([{ ...long[0], backend: 'WebGPU', probe: 0 }])
    for (let t = 0; t < longCPU.length; t++) {
      assert.ok(Math.abs(longGPU[t].loss - longCPU[t].loss) < 1e-4)
      assert.equal(quiet[t].loss, longGPU[t].loss)
      assert.deepEqual(quiet[t].layers, longGPU[t].layers)
    }
    console.log('GPU curvature and independent vs batched execution passed')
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
  if (process.env.WEBRUN_PRECISION) {
    await p.setViewportSize({ width: 1366, height: 840 })
    await click('Sweeps')
    await click('Compare precision · 40 trials')
    await p.locator('.sweep-side .primary').click()
    await p
      .locator('.sweeps .page-head p', { hasText: '40 / 40 complete · 0 diverged · 0 errors' })
      .waitFor({ timeout: 90000 })
    await p.getByLabel('Sweep metric').selectOption('Paired Δ loss')
    await p.getByLabel('Compare precision', { exact: true }).selectOption('BF16 + master')
    await p.locator('.heatmap button').first().click()
    await p.getByText('2 pairs · 0 incomplete', { exact: false }).first().waitFor()
    const ready = p.waitForEvent('download')
    await click('Export CSV')
    await (await ready).saveAs(process.env.WEBRUN_PRECISION)
    console.log('Saved precision matrix and checked paired heatmap')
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
  await checkWorkspace(browser, url)
} finally {
  await browser?.close()
  server.httpServer.close()
}
