import assert from 'node:assert/strict'
import { createServer } from 'vite'

const server = await createServer({
  server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true },
})
try {
  const load = (name) => server.ssrLoadModule('/src/' + name + '.ts')
  const { base, study, mini, full, pilot, expand } = await load('config')
  const { validate } = await load('graph')
  const { graphLayout, cardWidth, cardHeight, role } = await load('graphLayout')
  const { compatible, denseLayout } = await load('gpu-layout')
  const { groupTasks, profile } = await load('execution')
  const { planSweep, estimateSweep, summarize } = await load('sweep')
  const { makeRun, extendRun, appendProgress, restartRun, forkRun, configAt, phases, rankRuns } =
    await load('run')
  const { csv } = await load('export')
  const { experiments, presetFor } = await load('experiments')
  const { scores, axesText, parsed } = await load('sweep')
  function checkGraph(g) {
    for (const grouped of [false, true])
      for (const narrow of [false, true]) {
        const { cards, bands, byId, wires, width, height } = graphLayout(g, grouped, narrow)
        assert.equal(byId.size, g.nodes.length)
        assert.equal(bands.length, g.layers)
        if (!grouped) assert.equal(cards.length, g.nodes.length)
        const seen = new Set()
        for (const card of cards) {
          assert.ok(card.x >= 0 && card.x + cardWidth <= width)
          assert.ok(card.y >= 0 && card.y + cardHeight <= height)
          for (const other of seen) {
            assert.ok(
              Math.abs(card.x - other.x) >= cardWidth || Math.abs(card.y - other.y) >= cardHeight,
            )
          }
          for (const member of card.members) assert.equal(byId.get(member.id), card)
          seen.add(card)
        }
        // Collapsing layers may hide internal edges, never connections between groups.
        const expected = new Set()
        for (const node of g.nodes) {
          const dest = byId.get(node.id)
          for (const input of node.from) {
            const src = byId.get(input)
            if (src !== dest) expected.add(src.tensor.id + '-' + dest.tensor.id)
          }
        }
        assert.equal(wires.length, expected.size)
        for (const { from, to, path } of wires) {
          assert.ok(expected.delete(from + '-' + to))
          assert.doesNotMatch(path, /NaN|Infinity/)
        }
      }
  }
  const branch = validate({
    ...base,
    model: 'Custom',
    graph: 'h = dense(x, 4)\na = tanh(h)\nout = dense(add(a, h), 1)\nunused = sin(out)',
    loss: 'Custom',
    objective: 'square(out)',
  })
  checkGraph(branch)
  assert.equal(role(branch, branch.nodes[branch.output + 1]), 'Activation')
  assert.equal(role(branch, branch.nodes.at(-1)), 'Loss')
  const residual = graphLayout(branch, true, false)
  assert.ok(residual.wires.some((w) => w.skip))
  assert.notEqual(residual.byId.get(5), residual.byId.get(6))
  assert.equal(presetFor(base).topic, 'Standard')
  const titles = new Set()
  let trials = 0
  for (const e of experiments) {
    assert.ok(!titles.has(e.title), e.title)
    titles.add(e.title)
    const g = validate(e.config)
    checkGraph(g)
    if (e.tensor)
      assert.ok(
        g.nodes.find((n) => n.name === e.tensor),
        e.title,
      )
    if (e.chart === 'By layer') assert.ok(g.layers <= 8)
    if (e.chart === 'With 2/η') {
      assert.equal(e.config.batch, e.config.size)
      assert.equal(e.config.optimizer, 'SGD')
      assert.equal(e.config.momentum, 0)
    }
    assert.ok(scores.includes(e.score))
    assert.ok(Object.values(e.axes).filter((axis) => axis.length > 1).length >= 2)
    const rows = expand(e.config, parsed(axesText(e.axes)))
    assert.equal(rows.filter((c) => presetFor(c) === e).length, 1, e.title)
    assert.ok(estimateSweep(rows).keep, e.title)
    trials += rows.length
  }
  console.log(experiments.length, 'presets and', trials, 'sweep configurations validated')

  // A resumed study should dispatch exactly the missing pilot runs first.
  const matrix = expand(study, full)
  const initial = planSweep(matrix, [])
  const pilotKeys = new Set(expand(study, pilot).map((c) => JSON.stringify(c)))
  assert.equal(initial.priorityCount, pilotKeys.size)
  assert.equal(initial.group.length, 2304)
  assert.ok(
    initial.order.slice(0, initial.priorityCount).every((r) => pilotKeys.has(JSON.stringify(r.c))),
  )
  const completed = initial.order.slice(0, 8).map((r) => ({ ...r, done: true }))
  completed[0].legacy = true
  completed[1].error = 'interrupted'
  completed[2].cancelled = true
  const resumed = planSweep(matrix, completed)
  assert.equal(resumed.priorityCount, pilotKeys.size - 5)
  assert.equal(resumed.order.length, matrix.length - 5)
  assert.deepEqual(
    resumed.group.map((r) => r.id),
    initial.group.map((r) => r.id),
  )
  assert.deepEqual(
    resumed.order.slice(0, 3).map((r) => r.id),
    completed.slice(0, 3).map((r) => r.id),
  )
  assert.equal(new Set(resumed.order.map((r) => r.id)).size, resumed.order.length)
  assert.equal(
    planSweep(
      matrix.map((c) => ({ ...c, width: 64 })),
      [],
    ).priorityCount,
    0,
  )
  assert.equal(estimateSweep(matrix).keep, false)
  assert.equal(estimateSweep(expand(study, mini)).keep, true)
  assert.throws(() => estimateSweep(matrix.map((c) => ({ ...c, steps: 10000 }))), /history is too large/)

  const trial = (seed, precision, val, divergent = false) => ({
    ...makeRun(seed, { ...study, seed, precision }),
    done: true,
    divergent,
    rows: [{ val }],
  })
  const trialsToRank = [
    trial(1, 'FP32', 0, true),
    trial(2, 'FP32', 0.5),
    trial(3, 'FP32', 0.1),
    trial(4, 'FP32', 0.1),
    makeRun(5, base),
    { ...trial(6, 'FP32', 0.01), cancelled: true },
  ]
  assert.deepEqual(
    rankRuns(trialsToRank, 'Lowest validation loss').map((r) => r.id),
    [3, 4, 2, 1, 5, 6],
  )
  assert.deepEqual(
    trialsToRank.map((r) => r.id),
    [1, 2, 3, 4, 5, 6],
  )
  const pairs = summarize(
    [
      trial(1, 'FP32', 1),
      trial(1, 'BF16', 1.25),
      trial(2, 'FP32', 0.5),
      trial(2, 'BF16', 0.125),
      trial(3, 'FP32', 2),
      trial(4, 'FP32', 1),
      trial(4, 'BF16', 0, true),
    ],
    'Paired Δ loss',
    'BF16',
  )
  assert.equal(pairs.median, -0.0625)
  assert.equal(pairs.n, 2)
  assert.equal(pairs.failedPairs, 1)
  assert.equal(pairs.incompletePairs, 1)

  // The computed schedule shares only tasks that can use the same kernel layout.
  const tasks = expand(study, { seed: [1, 2], lr: [0.1, 0.2], activation: ['Tanh', 'ReLU'] }).map(
    (c, id) => ({ id, c }),
  )
  const groups = Array.from(groupTasks(tasks, true))
  assert.deepEqual(
    groups.map((g) => g.length),
    [4, 4],
  )
  assert.ok(groups.flat().every((r) => r.c.record === 'Replay'))
  assert.equal(tasks[0].c.record, study.record)
  const c = { ...base, model: 'MLP', activation: 'Sigmoid', precision: 'BF16 + master', steps: 2 }
  const g = validate(c)
  assert.ok(compatible(c))
  assert.ok(!compatible({ ...c, activation: 'SiLU' }))
  const layout = denseLayout(c, g, 3, c.batch)
  assert.equal(layout.blocks, 4)
  assert.equal(layout.storage, 2)
  assert.equal(g.stateBytes, g.count * 4 * layout.blocks)
  assert.deepEqual(layout.command(0), [
    c.batch,
    3,
    g.count,
    3 + (g.layers - 1) * c.width,
    2,
    c.width,
    0,
    2,
    0,
    0,
    g.layers,
    3,
  ])
  assert.equal(layout.command(g.layers)[8], g.params.at(-2).offset)
  assert.equal(layout.command(g.layers)[9], g.layers)

  const row = (t) => ({ t, loss: t, grad: 0, stalled: 0, layers: [] })
  const state = (t) => ({ t, buf: new Float32Array([t]) })
  const progress = (times) => ({
    type: 'progress',
    id: 1,
    rows: times.map(row),
    states: times.map(state),
    done: true,
    path: 'WASM',
    ms: 12,
    profile: { ...profile(g, 1, 1, 'Test'), wall: 10 },
    cancelled: false,
    divergent: false,
  })
  const original = makeRun(1, c)
  appendProgress(original, progress([0, 1, 2]))
  original.rows[2].val = 0.25
  const next = { ...c, steps: 4, lr: 0.25 }
  const extended = extendRun(original, next)
  const chunk = progress([2, 3, 4])
  appendProgress(extended, chunk, original)
  restartRun(extended, original.states.at(-1), original)
  appendProgress(extended, chunk, original)
  assert.equal(chunk.rows.length, 3)
  assert.equal(original.rows.length, 3)
  assert.equal(extended.rows[2].val, 0.25)
  assert.equal(extended.profile.wall, 20)
  assert.equal(extended.ms, 24)
  assert.deepEqual(
    extended.rows.map((r) => r.t),
    [0, 1, 2, 3, 4],
  )
  assert.deepEqual(
    extended.states.map((s) => s.t),
    [0, 1, 2, 3, 4],
  )
  assert.equal(configAt(extended, 1), c)
  assert.equal(configAt(extended, 2), next)
  // The quoted graph expression itself spans several lines.
  assert.equal(csv([extended]).match(/^1,/gm)?.length, 5)
  const fork = forkRun(2, { ...next, lr: 0.4 }, extended, state(3))
  assert.deepEqual(
    phases(fork).map((p) => [p.start, p.stop]),
    [
      [0, 2],
      [2, 3],
      [3, 4],
    ],
  )
  appendProgress(fork, { ...progress([3, 4]), id: fork.id })
  restartRun(fork, state(3))
  assert.deepEqual(
    fork.rows.map((r) => r.t),
    [0, 1, 2],
  )
  assert.throws(() => extendRun({ ...original, states: [state(0)] }, next), /matching final checkpoint/)
  console.log(
    'Sweep planning, paired metrics, batching, GPU layouts, forks and checkpoint retries passed',
  )
} finally {
  await server.close()
}
