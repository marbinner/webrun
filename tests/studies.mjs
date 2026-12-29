import assert from 'node:assert/strict'

export async function checkStudies(server, make, experiments) {
  const { Detector, branches, crossing } = await server.ssrLoadModule('/src/timing.ts')
  const { analyze } = await server.ssrLoadModule('/src/stability.ts')
  const { withDataset, base } = await server.ssrLoadModule('/src/config.ts')
  const { compile } = await server.ssrLoadModule('/src/graph.ts')
  const { Gradient } = (await server.ssrLoadModule('/src/abi.ts')).BufferKind
  const near = (a, b, tolerance = 1e-8) => assert.ok(Math.abs(a - b) < tolerance, [a, b].join(' vs '))
  const config = (title) => experiments.find((e) => e.title === title).config
  const native = { ...withDataset(base, 'CIFAR-10'), resolution: 'Native' }
  assert.equal(compile({ ...native, width: 128, depth: 3 }).count, 427658)
  assert.equal(compile({ ...native, model: 'Custom' }).nodes[0].cols, 3072)
  assert.equal(withDataset(native, 'Moons').graph, base.graph)
  for (const [model, loss, dataset, activation = 'GELU'] of [
    ['MLP', 'Half-squared', 'CIFAR-10'],
    ['CNN', 'Cross-entropy', 'MNIST'],
    ['RNN', 'Cross-entropy', 'MNIST', 'Band 0.75'],
    ['RNN', 'Cross-entropy', 'MNIST', 'Moment Balance'],
    ['RNN', 'Cross-entropy', 'MNIST', 'Rational Bend'],
    ['MLP', 'Cross-entropy', 'MNIST', 'Damped Bend'],
    ['MLP', 'Cross-entropy', 'MNIST', 'Centered Huber'],
    ['MLP', 'Cross-entropy', 'MNIST', 'Centered Dip'],
    ['Transformer', 'MSE', 'Fashion-MNIST'],
  ]) {
    const m = make({
      dataset,
      resolution: 'Quarter',
      size: 32,
      batch: 32,
      activation,
      precision: 'FP64',
      depth: model === 'RNN' ? 2 : 1,
      model,
      loss,
    })
    const { test, train, w, graph } = m
    const n = train.length
    assert.equal(new Set([...train.ids, ...test.ids]).size, n + test.length)
    assert.ok(train.ids.every((id, i) => id % 10 === i % 10 && id < 4100))
    assert.ok(test.ids.every((id) => id >= 4100))
    const channels = train.shape.channels
    for (let k = 0; k < channels; k++) {
      const samples = train.rows.flatMap((x) => [...x].filter((_, i) => i % channels === k))
      near(samples.reduce((a, b) => a + b, 0) / samples.length, 0)
      near(samples.reduce((a, b) => a + b * b, 0) / samples.length, 1)
    }
    const result = m.grad(0)
    const logits = m.view(graph.nodes[graph.output], 0, n)
    let ref = 0
    for (let i = 0; i < n; i++) {
      const scores = logits.slice(10 * i, 10 * i + 10)
      const sum = scores.reduce((s, z) => s + Math.exp(z), 0)
      for (const [j, z] of scores.entries()) {
        const y = Number(j === i % 10)
        ref +=
          loss === 'Cross-entropy'
            ? y * (Math.log(sum) - z)
            : loss === 'MSE'
              ? (Math.exp(z) / sum - y) ** 2 / 10
              : (z - y + 0.1) ** 2 / 2
      }
    }
    near(result, ref / n)
    // Check both differentiation passes with a central difference in parameter space.
    const state = m.state(0)
    const grad = () => graph.params.flatMap((p) => [...m.view(p, Gradient)])
    const direction = Float64Array.from(
      { length: graph.count },
      (_, i) => Math.cos(3 * i) / Math.sqrt(graph.count),
    )
    const dot = grad().reduce((s, g, i) => s + g * direction[i], 0)
    const addr = w.scratch(graph.count)
    new Float64Array(w.memory.buffer, addr, graph.count).set(direction)
    const hv = w.hvp(n)
    const product = new Float64Array(w.memory.buffer, hv, graph.count).slice()
    const delta = 1e-5
    function perturb(sign) {
      m.load(state)
      for (const p of graph.params) {
        const values = m.view(p)
        for (let i = 0; i < values.length; i++) values[i] += sign * delta * direction[p.offset + i]
      }
      return { value: m.grad(0), grad: grad() }
    }
    const a = perturb(1),
      b = perturb(-1)
    near(dot, (a.value - b.value) / (2 * delta))
    product.forEach((v, i) => near(v, (a.grad[i] - b.grad[i]) / (2 * delta), 1e-6))
  }
  assert.equal(crossing([1.11], 1), 0)
  assert.equal(crossing([0.9, 0.8, 0.89], 1), 2)
  assert.equal(crossing([1, 0.99, 1.02], 1), undefined)
  const c = config('CIFAR-10 · Move one parameter')
  const m = make(c)
  const rows = []
  let detector = new Detector(m.graph.count),
    at
  for (let t = 0; t <= c.steps; t++) {
    const row = m.row(t, 0)
    const dir = detector.observe(m, row)
    if (dir) at = { ...m.state(t), direction: dir }
    rows.push(row)
    if (t === 257) detector = new Detector(m.graph.count, structuredClone(detector.checkpoint()))
    if (t < c.steps) m.update(t)
  }
  const s = analyze({ c, rows })
  assert.deepEqual([s.alarm.k, s.predicted, s.event, s.error], [259, 276, 276, 0])
  assert.equal(s.alarm.constant.offset + s.alarm.k, 279)
  near(
    at.direction.reduce((a, b) => a + b * b, 0),
    1,
  )
  const trial = (method, alpha = 0) => branches(m, at, s.alarm, method, alpha)
  const edited = trial('One parameter')
  assert.deepEqual(
    edited[0].losses,
    rows.slice(at.t, at.t + 33).map((r) => r.loss),
  )
  assert.deepEqual(
    edited.map((r) => r.offset + at.t),
    [276, 272, 274, 278, 280],
  )
  const matched = trial('Matched control')
  assert.deepEqual(
    matched.map((r) => r.norm),
    edited.map((r) => r.norm),
  )
  assert.ok(matched.every((r) => r.offset === edited[0].offset && r.local !== s.alarm.local))
  const noisy = trial('Dense', 0.1)
  assert.notDeepEqual(noisy[0].losses, edited[0].losses)
  assert.deepEqual(noisy[0].losses, trial('One parameter', 0.1)[0].losses)
  console.log('Image objectives, derivatives, alarm history, timing shifts and paired controls passed')
}
