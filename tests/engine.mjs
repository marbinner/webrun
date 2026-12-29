import { checkStudies } from './studies.mjs'
import { createServer } from 'vite'
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const server = await createServer({
  server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true },
})
try {
  const { base, checked, profiles, acts, roundingStudy, expand } =
    await server.ssrLoadModule('/src/config.ts')
  const { ops, Op } = await server.ssrLoadModule('/src/abi.ts')
  const { compile } = await server.ssrLoadModule('/src/graph.ts')
  const { registerImages, imageNames, imagePath } = await server.ssrLoadModule('/src/images.ts')
  for (const name of imageNames) registerImages(name, readFileSync('public/' + imagePath(name)))
  const { Machine } = await server.ssrLoadModule('/src/engine.ts')
  const { experiments } = await server.ssrLoadModule('/src/experiments.ts')
  const { measurement, parseMetric, spacing, spectrum, spectralMetric } =
    await server.ssrLoadModule('/src/observables.ts')
  const module = new WebAssembly.Module(readFileSync('public/engine.wasm'))
  const make = (config = {}) =>
    new Machine(
      checked({ ...base, steps: 45, size: 32, batch: 7, width: 5, probeSize: 32, ...config }),
      new WebAssembly.Instance(module).exports,
    )
  const near = (x, y, tol = 1e-10) => assert.ok(Math.abs(x - y) < tol, x + ' and ' + y)
  const rustOps = Object.fromEntries(
    Array.from(
      readFileSync('engine/src/graph.rs', 'utf8').matchAll(/pub const (\w+): u32 = (\d+);/g),
      ([, name, code]) => [name, Number(code)],
    ),
  )
  assert.deepEqual(Op, rustOps)
  assert.equal(Object.keys(ops).length, Object.keys(Op).length)
  for (const activation of acts)
    assert.equal(ops[compile({ ...base, activation }).nodes[6].op], activation)
  // A linear interval for recurrent memory, pp. 1–2. Exercise the joins,
  // shoulders and repeated application in both the preview and WASM.
  const { band, memoryTrace } = await server.ssrLoadModule('/src/band.ts')
  const scalar = make({ model: 'Custom', graph: 'out = band(dense(x, 1))', precision: 'FP64' })
  scalar.view(scalar.graph.params[0]).set([1, 0])
  for (const initial of [-2, -0.75, -0.5, 0, 0.5, 0.75, 1, 2]) {
    let x = initial,
      slope = 1
    for (const point of memoryTrace(initial, 100)) {
      near(point.band.value, x)
      near(point.band.slope, slope)
      scalar.feed([[x, 0, 0]])
      x = scalar.w.run(1, scalar.graph.output, 1)
      slope *= scalar.view(scalar.graph.nodes[0], 1)[0]
    }
  }
  for (const x of [-1e250, 1e250]) {
    scalar.feed([[x, 0, 0]])
    near(scalar.w.run(1, scalar.graph.output, 1), Math.sign(x))
    near(scalar.view(scalar.graph.nodes[0], 1)[0], 0)
  }
  near(band(1).value, 0.75 + 0.25 / Math.sqrt(2))
  near(band(1).slope, 2 ** -1.5)
  const hundred = memoryTrace(0.5, 100).at(-1)
  assert.deepEqual(hundred.band, { value: 0.5, slope: 1 })
  near(hundred.tanh.value, 0.1187, 5e-5)
  near(hundred.tanh.slope, 0.0131, 5e-5)

  const recurrent = make({ model: 'RNN', depth: 2, activation: 'Band 0.75', precision: 'FP64' })
  assert.equal(recurrent.graph.params.length, 8)
  for (const name of ['R1', 'R2']) {
    const matrix = recurrent.graph.params.find((p) => p.name === name)
    const r = recurrent.view(matrix),
      width = matrix.cols
    for (let i = 0; i < width; i++)
      for (let j = 0; j < width; j++) {
        let dot = 0
        for (let k = 0; k < width; k++) dot += r[i * width + k] * r[j * width + k]
        near(dot, Number(i === j))
      }
  }
  // With one hidden unit, W=1 and R=0.5, both inputs are in the linear
  // interval and d(output)/dW includes the first and second step.
  const linear = make({ model: 'RNN', depth: 1, width: 1, activation: 'Band 0.75', precision: 'FP64' })
  const [w1, b1, r1, w2] = linear.graph.params
  linear.view(w1)[0] = linear.view(w2)[0] = 1
  linear.view(r1)[0] = 0.5
  linear.feed([
    [0.5, 0.125, 0],
    [-0.5, 0.25, 0],
  ])
  near(linear.w.run(2, linear.graph.output, 1), 0.375)
  near(linear.view(linear.graph.nodes[linear.graph.output], 0, 2)[1], 0)
  assert.deepEqual([...linear.view(linear.graph.nodes[0], 1, 2)], [0.5, 1, 0, 0])
  near(linear.view(r1, 1)[0], 0.5)
  near(linear.view(b1, 1)[0], 1.5)
  near(linear.view(w1, 1)[0], 0.375)
  // Compare plotted values and derivatives with the compiled graph and check
  // the sign-pair identity without assuming any particular input distribution.
  const { profile, momentBalance, signalTrace, spreadTrace, rationalBend, dampedBend } =
    await server.ssrLoadModule('/src/activationProfiles.ts')
  for (const activation of [
    'Rational Bend',
    'Damped Bend',
    'Moment Balance',
    'Centered Huber',
    'Centered Dip',
  ]) {
    for (const depth of [1, 6, 12, 32]) {
      const m = make({ activation, depth, width: 1, precision: 'FP64' })
      m.view(m.graph.params[0]).set([1, 0])
      const fn = profile(activation, depth)
      const beta = momentBalance(depth).alpha
      for (const x of [-50, -2.5, -0.25, 0, 0.5, 1, 2.5, 3, 50]) {
        m.feed([[x, 0, 0]])
        const { value, slope } = fn(x)
        near(m.w.run(1, 6, 1), value)
        near(m.view(m.graph.nodes[0], 1)[0], slope)
        assert.ok(slope > 0)
        if (activation === 'Moment Balance')
          near((value ** 2 + fn(-x).value ** 2) / 2, (1 - beta) * x * x + beta, 1e-9)
      }
      near(signalTrace(activation, depth, 1).at(-1).value, 1, 1e-5)
    }
    const expr = activation.toLowerCase().replaceAll(' ', '_')
    const m = make({
      model: 'Custom',
      graph: 'h = ' + expr + '(dense(x, 5))\nout = dense(h, 1)',
      actFormat: 'INT8',
    })
    assert.ok(Number.isFinite(m.grad(0)))
    const [input, act] = m.graph.nodes.slice(5, 7)
    for (const [i, x] of m.view(input).entries()) {
      const { value, slope } = profile(activation, 1)(x)
      near(m.view(act)[i], Math.max(-127, Math.min(127, Math.round(value * 127))) / 127, 1e-6)
      near(m.view(input, 1)[i], m.view(act, 1)[i] * slope, 1e-6)
    }
  }
  for (const q of [0.25, 2, 4])
    near(signalTrace('Moment Balance', 32, q).at(-1).value, 1 + (q - 1) * Math.exp(-0.125))

  // Check moments by integration on an independent grid. The identity
  // shortcut at q=1 in signalTrace cannot serve as a normalization test.
  for (const [name, coeffs] of [
    ['Rational Bend', rationalBend],
    ['Damped Bend', dampedBend],
  ]) {
    for (const depth of [1, 6, 12, 32, 64, 256]) {
      const f = profile(name, depth)
      const { a, b, c, mu, d, alpha } = coeffs(depth)
      let mean = 0,
        second = 0,
        g = 0,
        gg = 0
      for (let i = -1000; i <= 1000; i++) {
        const x = i / 100,
          p = Math.exp(-0.5 * x * x) / (100 * Math.sqrt(2 * Math.PI))
        const { value, slope } = f(x)
        mean += p * value
        second += p * value * value
        g += p * slope
        gg += p * slope * slope
      }
      near(mean, 0)
      near(second, 1)
      near(gg - g * g, alpha)
      const angle = Math.atan2((c * (1 + d * mu)) / Math.sqrt(d), b)
      const bottom = Math.tan((angle - Math.PI) / 3) / Math.sqrt(d)
      assert.ok(f(bottom).slope >= 0.16)
      for (const x of [-1e200, 1e200]) near(f(x).slope, a)
    }
    const a = spreadTrace(name, 32, 1)
    assert.deepEqual(a, spreadTrace(name, 32, 1))
    assert.deepEqual(a[0], { median: 1, span: 0 })
    assert.equal(a.length, 33)
    assert.ok(a.at(-1).span > 0)
  }
  assert.ok(
    spreadTrace('Damped Bend', 32, 1).at(-1).span < spreadTrace('Moment Balance', 32, 1).at(-1).span,
  )
  // Numerical coefficients from A depth-scaled Gaussian Dip, p. 1.
  const { gaussianDip, fixedDip } = await server.ssrLoadModule('/src/gaussianDip.ts')
  for (const [depth, alpha, a, c, b] of [
    [6, 0.25, 0.8660254, 0.4192505, 1.1397535],
    [8, 0.217112, 0.8848097, 0.3907018, 1.0621423],
    [12, 0.146054, 0.9240918, 0.3204503, 0.8711603],
    [16, 0.110058, 0.9433672, 0.2781731, 0.7562274],
    [32, 0.05543, 0.97189, 0.197413, 0.536677],
    [64, 0.027818, 0.9859931, 0.1398501, 0.3801896],
  ]) {
    const d = gaussianDip(depth)
    near(d.alpha, alpha, 5e-7)
    near(d.a, a, 1e-7)
    near(d.b, b, 1e-7)
    near(d.c, c, 1e-7)
  }
  assert.ok(gaussianDip(7).alpha < 0.25)
  for (const activation of ['Gaussian Dip', 'Fixed Dip']) {
    const dip = activation === 'Gaussian Dip' ? gaussianDip(12) : fixedDip
    const { a, b, c } = dip
    const m = make({ activation, depth: 12, precision: 'FP64' })
    const hidden = m.graph.nodes.filter((p) => p.coefficients)
    assert.equal(hidden.length, 12)
    assert.ok(hidden.every((p) => p.coefficients === dip && p.id < m.graph.output))
    m.grad(0)
    for (const p of hidden) {
      const input = m.graph.nodes[p.from[0]]
      const values = m.view(p)
      const grads = m.view(p, 1)
      const upstream = m.view(input, 1)
      for (const [i, x] of m.view(input).entries()) {
        const e = Math.exp(-0.5 * x * x)
        near(values[i], a * x + c - b * e)
        near(upstream[i], grads[i] * (a + b * x * e))
      }
    }
  }
  const rounded = make({ activation: 'Gaussian Dip', depth: 12, actFormat: 'INT8' })
  rounded.grad(0)
  const [input, act] = rounded.graph.nodes.slice(5, 7)
  for (const [i, x] of rounded.view(input).entries()) {
    const { a, b, c } = act.coefficients
    const e = Math.exp(-0.5 * x * x)
    const q = Math.round((a * x + c - b * e) * 127)
    near(rounded.view(act)[i], Math.min(127, Math.max(-127, q)) / 127, 1e-7)
    near(rounded.view(input, 1)[i], rounded.view(act, 1)[i] * (a + b * x * e), 1e-6)
  }
  const custom = make({
    model: 'Custom',
    graph: [
      'a = gaussian_dip(dense(x, 4))',
      'b = fixed_dip(a)',
      'c = tanh(a)',
      'h = gaussian_dip(gaussian_dip(gaussian_dip(gaussian_dip(gaussian_dip(add(b, c))))))',
      'out = dense(h, 1)',
      'unused = gaussian_dip(h)',
    ].join('\n'),
  })
  assert.equal(custom.graph.nodes.find((p) => p.name === 'a').coefficients, gaussianDip(7))
  assert.equal(custom.graph.nodes.find((p) => p.name === 'b').coefficients, fixedDip)
  assert.ok(Number.isFinite(custom.grad(0)))
  assert.equal(expand(base, roundingStudy).length, 40)
  for (const e of experiments) {
    const trials = process.env.WEBRUN_PRESETS ? expand(e.config, e.axes) : [e.config]
    for (const c of trials) {
      const engine = make(c)
      let stalled = 0
      for (let t = 0; t <= c.steps; t++) {
        const row = engine.row(t, stalled)
        assert.ok(Number.isFinite(row.grad + row.loss + row.weight), e.title)
        if (t % c.probe === 0 || t % c.valid === 0 || t === c.steps) await engine.extra(row)
        if (t === c.steps) {
          assert.ok(Number.isFinite(row.acc + row.val + row.stalled), e.title)
          if (c.probe) assert.ok(Number.isFinite(row.lambda), e.title)
        } else stalled = engine.update(t)
      }
    }
  }
  console.log(
    'WASM training passed for all experiment presets' +
      (process.env.WEBRUN_PRESETS ? ' and sweeps' : ''),
  )
  await checkStudies(server, make, experiments)
  const analytic = spectrum(new Float64Array([3, 4, 0, 0, 0, 2]), 3)
  near(analytic[0], 5)
  near(analytic[1], 2)
  const dependent = spectrum(new Float64Array([1, 2, 2, 4]), 2)
  near(dependent[0], 5)
  near(dependent[1], 0)
  near(spectralMetric('condition_number', analytic, 3), 2.5)
  near(spectralMetric('stable_rank', analytic, 3), 29 / 25)
  near(spectralMetric('numerical_rank', dependent, 2), 1)
  near(spectralMetric('effective_rank', new Float64Array([3, 3, 3, 0]), 4), 3)
  near(spectralMetric('effective_rank', dependent, 2), 1)
  assert.equal(spectralMetric('condition_number', dependent, 2), Infinity)
  for (const s of [1e-230, 1, 1e230]) {
    const transposed = spectrum(new Float64Array([3 * s, 0, 4 * s, 0, 0, 2 * s]), 2)
    near(spectralMetric('condition_number', transposed, 3), 2.5)
  }
  const toy = make({ width: 2, depth: 1, precision: 'FP64', optimizer: 'SGD', momentum: 0, decay: 0 })
  const W = toy.graph.params[0]
  toy.view(W).fill(0)
  toy.grad(0)
  const now = toy.state(0)
  const after = toy.state(1)
  const readUpdate = (expr) => measurement(toy, 0, after)(parseMetric(expr, toy.graph))
  // Deliberately use a prescribed next checkpoint, distinct from a replay.
  after.buf.set([3, 0, 0, -1])
  near(readUpdate('condition_number(stored_update(W1))'), 3)
  near(readUpdate('stable_rank(stored_update(W1))'), 10 / 9)
  near(readUpdate('numerical_rank(stored_update(W1))'), 2)
  near(readUpdate('effective_rank(stored_update(W1))'), 4 / 3 ** 0.75)
  near(readUpdate('sum(stored_update(W1))'), 2)
  after.buf.set([1, 2, 2, 4])
  assert.equal(readUpdate('condition_number(stored_update(W1))'), Infinity)
  after.buf.fill(0)
  assert.ok(Number.isNaN(readUpdate('condition_number(stored_update(W1))')))
  assert.ok(Number.isNaN(readUpdate('stable_rank(stored_update(W1))')))
  near(readUpdate('numerical_rank(stored_update(W1))'), 0)
  assert.ok(Number.isNaN(readUpdate('effective_rank(stored_update(W1))')))
  assert.deepEqual(toy.state(0), now)
  const { runPanels } = await server.ssrLoadModule('/src/app/runPanels.ts')
  const rows = [4, 2, 3].map((loss, t) => ({
    t,
    loss,
    grad: 5,
    layers: [3, 4],
    val: t === 1 ? undefined : loss + 1,
  }))
  const run = { id: 1, c: base, rows }
  const curves = runPanels(
    run,
    { ...run, id: 2, rows: rows.slice(2) },
    { gap: true, 'best-loss': true, volatility: true, 'layer-share': true },
  )
  const ys = (id, i = 0) => curves.find((p) => p.id === id).series[i].ys
  assert.deepEqual(ys('best-loss'), [4, 2, 2])
  assert.equal(ys('best-loss', 1)[2], 3)
  assert.equal(ys('gap')[1], undefined)
  assert.equal(ys('gap')[2], 1)
  near(ys('volatility')[2], Math.sqrt(2 / 3))
  near(ys('layer-share')[0], 64)
  assert.equal(curves.find((p) => p.id === 'rate').series.length, 0)
  near(spacing(1, 'BF16 + master'), 1 / 128)
  near(spacing(0, 'FP8 E4M3'), 2 ** -9)
  for (const precision of profiles) {
    const ref = make({ precision }),
      observed = make({ precision })
    const saved = ref.state(0)
    const interrupted = make({ precision, steps: 17 })
    for (let t = 0; t < 17; t++) {
      interrupted.grad(t)
      interrupted.update(t)
    }
    const resumed = make({ precision })
    resumed.load(interrupted.state(17))
    for (let t = 17; t < ref.c.steps; t++) {
      resumed.grad(t)
      resumed.update(t)
    }
    for (let t = 0; t <= ref.c.steps; t++) {
      assert.equal(observed.grad(t), ref.grad(t))
      const metric = measurement(observed, t)
      const read = (expr) => metric(parseMetric(expr, observed.graph))
      if (t % 7 === 0) {
        near(read('norm(grad(W1))'), Math.sqrt(observed.w.sumsq(2, 1, 1)), 1e-6)
        near(read('norm(grad(W1) - edge(W1, 3, 1))'), 0)
        assert.ok(Number.isFinite(read('max(singular_values(W1))')))
        const sv = spectrum(observed.view(observed.graph.params[0], 1), 5)
        near(read('condition_number(grad(W1))'), sv[0] / sv[1])
        assert.ok(read('stable_rank(grad(W1))') >= 1)
        assert.ok(Number.isFinite(read('fraction(abs(update(W1)) < ulp(W1))')))
        const perSample = Array.from({ length: 7 }, (_, j) => read('at(samplegrad(W1, ' + j + '), 0)'))
        near(read('at(grad(W1),0)'), perSample.reduce((s, x) => s + x) / 7, 1e-5)
        if (precision.includes('master')) assert.ok(Number.isFinite(read('norm(master(W1))')))
        const before = ref.state(t)
        const change = read('at(stored_update(W1),0)')
        assert.deepEqual(observed.state(t), before)
        if (t < ref.c.steps) {
          ref.update(t)
          observed.update(t)
          near(change, ref.state(t + 1).buf[0] - before.buf[0], 1e-6)
        }
      } else if (t < ref.c.steps) {
        ref.update(t)
        observed.update(t)
      }
    }
    const end = ref.state(ref.c.steps)
    assert.deepEqual(observed.state(ref.c.steps), end)
    assert.deepEqual(resumed.state(ref.c.steps), end)
    ref.load(saved)
    ref.advance(saved.t, ref.c.steps)
    const summary = ref.graphSummary(ref.c.steps)
    ref.inspect(summary, 2, 'WASM', saved.t)
    assert.deepEqual(ref.state(ref.c.steps), end)
  }
  const m = make()
  m.grad(0)
  const obs = measurement(m, 0)
  for (const expr of [
    'window.alert(1)',
    'at(W1, -1)',
    'unknown(W1)',
    'norm(T999)',
    'edge(W1, 999, 0)',
    'momentum(T6)',
    'W1 + W1',
    'norm(W1) junk',
  ])
    assert.throws(() => obs(parseMetric(expr, m.graph)), expr)
  console.log(
    'Activation mapping, spectral checks, per-example gradients, all ' +
      profiles.length +
      ' precision profiles and exact observed vs unobserved WASM replays passed',
  )
} finally {
  await server.close()
}
