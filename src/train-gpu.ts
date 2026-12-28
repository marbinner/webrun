import type { Runtime } from './protocol'
import { machine, interval, type Row } from './engine'
import { valid, profile, type Task, type TrainingOptions } from './execution'
import { type Config, limits } from './config'
import type { Graph } from './graph'
import { createProbe } from './curvature'
import { GpuBatch, type GPUContext } from './gpu'
import { probeMemory, chunk } from './gpu-layout'

// Warm up and measure disposable copies so calibration never advances a real run.
export async function calibrate(context: GPUContext, c: Config, g: Graph, count: number) {
  const trial = await machine(c)
  const test = new GpuBatch(
    context,
    Array.from({ length: count }, () => c),
    g,
    Array.from({ length: count }, () => trial.state(0)),
  )
  try {
    trial.grad(0)
    trial.update(0)
    await test.advance(0, 1, false)
    const amount = Math.min(c.steps, g.count * c.batch > 1e6 ? 2 : 6)
    let t0 = performance.now()
    for (let t = 0; t < amount; t++) {
      trial.grad(t)
      trial.update(t)
    }
    const cpuMs = (performance.now() - t0) / amount
    t0 = performance.now()
    await test.advance(0, amount, false)
    const gpuMs = (performance.now() - t0) / (amount * count)
    return { cpu: cpuMs, gpu: gpuMs }
  } finally {
    test.destroy()
  }
}

export async function trainGpu(
  context: GPUContext,
  tasks: Task[],
  { sweep, start, reason, calibration }: TrainingOptions,
  { send, yieldUI, stopping }: Runtime,
) {
  const c = tasks[0].c,
    begin = performance.now(),
    path = 'WebGPU'
  // The GPU owns all active states. One WASM graph suffices to initialize
  // and validate lanes sequentially, even for large batches of models.
  const m = await machine(c, start)
  const graph = m.graph
  const configs = tasks.map((task) => task.c)
  const stats = profile(graph, tasks.length, 1, reason, calibration)
  const states = configs.map((config, i) => {
    if (start) return { t: start.t, buf: start.buf.slice() }
    if (i) {
      m.selectLane(config)
      m.initializeWeights()
    }
    return m.state(0)
  })
  const engine = new GpuBatch(context, configs, graph, states)
  let t = states[0].t
  const stride = c.record === 'Full' ? 1 : Math.max(8, interval(c, graph))
  const initial = states.map((state, i) => (sweep && tasks[i].keep ? state : undefined))
  const history: Row[][] = tasks.map(() => []),
    failed = new Set<number>(),
    stalled = tasks.map(() => 0)
  let probe: Awaited<ReturnType<typeof createProbe>> | undefined
  try {
    const budget = probeMemory(c, graph)
    if (budget > 0 && budget * tasks.length <= limits.gpuProbe) {
      probe = await createProbe(context, configs, graph, engine.state)
    }
    stats.setup = performance.now() - begin
    while (t <= c.steps) {
      const cancelled = stopping() && !sweep && t < c.steps
      const final = cancelled || t === c.steps
      if (cancelled && states[0].t !== t) states[0] = await engine.snapshot(t)
      const checkpoint = final || t % stride === 0 || t === (start?.t ?? 0)
      const wantProbe = c.probe && (final || t % c.probe === 0)
      let phase = performance.now()
      const curvature = probe && wantProbe ? await probe.run(m) : undefined
      if (curvature) {
        stats.probePath = 'WebGPU'
        stats.probe += performance.now() - phase
      }
      const measurements: (Partial<Row> | undefined)[] = []
      const finalRows: Row[] = []
      for (const [i, config] of configs.entries()) {
        if (failed.has(i)) continue
        if (final || t % c.valid === 0 || (c.probe && t % c.probe === 0)) {
          phase = performance.now()
          if (final || t % c.valid === 0 || !probe) {
            m.selectLane(config)
            m.loadWeights(states[i])
          }
          stats.record += performance.now() - phase
          phase = performance.now()
          const row = final ? (finalRows[i] = m.row(t, stalled[i])) : { t }
          stats.train += performance.now() - phase
          await m.extra(row, !!probe, stats, final)
          if (curvature) Object.assign(row, curvature[i])
          measurements[i] = row
        }
      }
      let end = Math.min(c.steps, t + chunk)
      const needs = (v: number) =>
        v === c.steps ||
        v % c.valid === 0 ||
        (c.probe && v % c.probe === 0) ||
        (!sweep && v % stride === 0)
      for (let j = t + 1; j < end; j++)
        if (needs(j)) {
          end = j
          break
        }
      phase = performance.now()
      const result = !final
        ? await engine.advance(
            t,
            end - t,
            end === c.steps ||
              end % c.valid === 0 ||
              (!probe && !!c.probe && end % c.probe === 0) ||
              (!sweep && end % stride === 0),
          )
        : null
      stats.train += performance.now() - phase
      stats.wall = performance.now() - begin
      for (const [i, task] of tasks.entries()) {
        if (failed.has(i)) continue
        const rows = result ? result[i].rows : [finalRows[i]]
        if (result && measurements[i]) Object.assign(rows[0], measurements[i])
        if (result)
          for (const row of rows) {
            const curr = row.stalled
            row.stalled = stalled[i]
            stalled[i] = curr
          }
        const bad = rows.findIndex((r) => !valid(r))
        if (bad !== -1) {
          rows.splice(bad + 1)
          failed.add(i)
        }
        const done = final || bad !== -1
        const record = sweep
          ? task.keep && done && bad === -1
            ? [initial[i]!, states[i]]
            : []
          : checkpoint
            ? [states[i]]
            : []
        history[i].push(...rows)
        if (done || !sweep) {
          send(
            {
              type: 'progress',
              profile: stats,
              id: task.id,
              rows: history[i],
              states: record,
              path,
              done,
              cancelled,
              divergent: bad !== -1,
              ms: performance.now() - begin,
              lanes: tasks.length,
            },
            record.map((x) => x.buf.buffer as ArrayBuffer),
          )
          history[i] = []
        }
        if (result?.[i].state) states[i] = result[i].state!
      }
      if (final || failed.size === tasks.length) break
      t = end
      // WebGPU readbacks already yield to the event loop. Check for pause
      // without adding a timer between each submitted chunk.
      await yieldUI()
    }
  } finally {
    probe?.destroy()
    engine.destroy()
  }
}
