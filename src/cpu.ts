import { Detector } from './timing'
import type { Runtime } from './protocol'
import { machine, interval, type State, type Row } from './engine'
import { profile, valid, type TrainingOptions, type Task } from './execution'
export async function cpu(
  { id, c, keep, forkMinimum }: Task,
  { sweep, reason, threads, start, calibration }: TrainingOptions,
  { send, yieldUI, stopping }: Runtime,
) {
  const now = performance.now()
  const eng = await machine(c, start)
  const detector =
    c.timing === 'Monitor' && (!start?.t || start.monitor || forkMinimum !== undefined)
      ? new Detector(eng.graph.count, start?.monitor, forkMinimum)
      : undefined
  const stride = interval(c, eng.graph),
    t0 = start?.t ?? 0
  const stats = profile(eng.graph, 1, threads, reason, calibration)
  stats.setup = performance.now() - now
  let last = now,
    rows: Row[] = [],
    states: State[] = [],
    stalled = 0
  const path = c.precision === 'FP64' ? 'WASM · FP64' : 'WASM'
  for (let t = t0; t <= c.steps; t++) {
    const cancelled = stopping() && t < c.steps
    let phase = performance.now()
    if (
      sweep
        ? keep && (t === t0 || t === c.steps)
        : cancelled || t === t0 || t === c.steps || t % stride === 0
    )
      states.push(eng.state(t))
    stats.record += performance.now() - phase
    phase = performance.now()
    const row = eng.row(t, stalled)
    const direction = t === t0 && start?.monitor ? undefined : detector?.observe(eng, row)
    if (detector && !sweep && (cancelled || t === c.steps))
      states.at(-1)!.monitor = detector.checkpoint()
    if (direction && !sweep) {
      if (states.at(-1)?.t !== t) states.push(eng.state(t))
      states.at(-1)!.direction = direction
    }
    stats.train += performance.now() - phase
    if (
      (cancelled || t === c.steps || t % c.valid === 0 || (c.probe && t % c.probe === 0)) &&
      valid(row)
    )
      await eng.extra(row, false, stats, cancelled)
    phase = performance.now()
    rows.push(row)
    const divergent = !valid(row),
      done = divergent || cancelled || t === c.steps
    if (!done) stalled = eng.update(t)
    stats.train += performance.now() - phase
    stats.wall = performance.now() - now
    if (done || performance.now() - last > 50 || (!sweep && t === t0)) {
      if (done || !sweep) {
        send(
          {
            type: 'progress',
            profile: stats,
            id,
            rows,
            states,
            path,
            done,
            cancelled,
            divergent,
            ms: performance.now() - now,
          },
          states.map((s) => s.buf.buffer as ArrayBuffer),
        )
        rows = []
        states = []
      }
      if (!done) {
        await yieldUI()
        last = performance.now()
      }
    }
    if (done) break
  }
}
