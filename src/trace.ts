import { machine, type Machine } from './engine'
import { type TraceRequest, type TraceEvent, send } from './protocol'
import { measurement, parseMetric } from './observables'

function compileFormulas(engine: Machine, formulas: string[]) {
  return formulas.map((expr) => {
    try {
      return parseMetric(expr, engine.graph)
    } catch (e) {
      return String(e)
    }
  })
}

// Programs contain tensor references and are valid only for this graph.
let cached: { key: string; engine: Machine; programs: ReturnType<typeof compileFormulas> } | undefined
self.onmessage = async ({ data }: MessageEvent<TraceRequest>) => {
  try {
    const { c, segments, formulas } = data
    const key = JSON.stringify([c, formulas])
    if (cached?.key !== key) {
      const engine = await machine(c, segments[0].state)
      cached = { key, engine, programs: compileFormulas(engine, formulas) }
    } else cached.engine.load(segments[0].state)
    const { engine, programs } = cached
    const rows = []
    for (const [index, { state, steps, after }] of segments.entries()) {
      if (index) engine.load(state)
      let cursor = state.t
      for (const t of steps) {
        engine.advance(cursor, t)
        engine.grad(t)
        const evaluate = measurement(engine, t, after)
        const values = programs.map((program, i) => {
          try {
            return typeof program === 'string' ? program : evaluate(program)
          } catch (e) {
            return String(e) + ' in ' + formulas[i]
          }
        })
        rows.push({ t, values })
        // Observations preserve this gradient. Consume it exactly once if
        // another requested step uses the same source checkpoint.
        if (t !== steps.at(-1)) engine.update(t)
        cursor = t + 1
      }
    }
    send<TraceEvent>({ rows })
  } catch (e) {
    send<TraceEvent>({ error: String(e) })
  }
}
