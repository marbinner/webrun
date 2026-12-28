import { machine, type Machine, type State } from './engine'
import type { Config } from './config'
import { measurement, parseMetric } from './observables'

// One checkpoint at a time bounds transient memory even in full recording mode.
// The observer has its own WASM instance, so it cannot affect the trainer.
let m: Machine | undefined,
  previous = ''
self.onmessage = async ({
  data,
}: {
  data: { c: Config; state: State; steps: number[]; formulas: string[] }
}) => {
  try {
    const { c, state, steps, formulas } = data
    const key = JSON.stringify(c)
    if (!m || previous !== key) {
      m = await machine(c)
      previous = key
    }
    m.load(state)
    const programs = formulas.map((s) => {
      try {
        return parseMetric(s, m!.graph)
      } catch (e) {
        return String(e)
      }
    })
    let cursor = state.t
    const rows = []
    for (const t of steps) {
      for (; cursor < t; cursor++) {
        m.grad(cursor)
        m.update(cursor)
      }
      m.grad(t)
      const evaluate = measurement(m, t)
      const values = programs.map((p, i) => {
        try {
          return typeof p === 'string' ? p : evaluate(p)
        } catch (err) {
          return String(err) + ' in ' + formulas[i]
        }
      })
      rows.push({ t, values })
    }
    self.postMessage({ rows })
  } catch (e) {
    self.postMessage({ error: String(e) })
  }
}
