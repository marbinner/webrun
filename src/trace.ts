import { machine, type Machine } from './engine'
import { type TraceRequest, type TraceEvent, send } from './protocol'
import { measurement, parseMetric } from './observables'

// One checkpoint at a time bounds transient memory even in full recording mode.
// The observer has its own WASM instance, so it cannot affect the trainer.
let m: Machine | undefined,
  previous = ''
self.onmessage = async ({ data }: MessageEvent<TraceRequest>) => {
  try {
    const { c, state, steps, formulas } = data
    const key = JSON.stringify(c)
    if (!m || previous !== key) {
      m = await machine(c)
      previous = key
    }
    const engine = m
    engine.load(state)
    const programs = formulas.map((s) => {
      try {
        return parseMetric(s, engine.graph)
      } catch (e) {
        return String(e)
      }
    })
    let cursor = state.t
    const rows = []
    for (const t of steps) {
      for (; cursor < t; cursor++) {
        engine.grad(cursor)
        engine.update(cursor)
      }
      engine.grad(t)
      const evaluate = measurement(engine, t)
      const values = programs.map((p, i) => {
        try {
          return typeof p === 'string' ? p : evaluate(p)
        } catch (err) {
          return String(err) + ' in ' + formulas[i]
        }
      })
      rows.push({ t, values })
    }
    send<TraceEvent>({ rows })
  } catch (e) {
    send<TraceEvent>({ error: String(e) })
  }
}
