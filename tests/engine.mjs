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
  const { measurement, parseMetric, spacing, spectrum } =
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
