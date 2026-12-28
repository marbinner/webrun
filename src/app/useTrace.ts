import { useEffect, useState } from 'react'
import { type Run, configAt } from '../run'
import type { Config } from '../config'
import type { TraceRequest } from '../protocol'
import { traceWorker } from '../workers'
export type Metric = { name: string; expr: string }
type Result = {
  ys: (number | undefined)[]
  low?: (number | undefined)[]
  high?: (number | undefined)[]
  error?: string
}
export function expandMetric(expr: string) {
  const inner = expr.trim().match(/^distribution\((.+)\)$/)?.[1]
  return inner ? [0.5, 0.1, 0.9].map((q) => 'quantile(' + inner + ', ' + q + ')') : [expr]
}
export type Trace = { data: Result[]; percent: number; error?: string }
const memo = new WeakMap<Run, { key: string; trace: Trace }>()
export function useTrace(r: Run | undefined, metrics: Metric[], stride: number, enabled: boolean) {
  const [result, set] = useState<Trace>()
  const last = r?.rows.at(-1)?.t ?? 0
  useEffect(() => {
    set(undefined)
    if (!r || !enabled || !metrics.length || !r.states.length || (!r.done && !r.cancelled)) return
    const dimensions = metrics.map((p) => expandMetric(p.expr))
    const formulas = dimensions.flat()
    const key = JSON.stringify([last, stride, dimensions])
    const hit = memo.get(r)
    if (hit?.key === key) {
      set(hit.trace)
      return
    }
    const trace: Trace = {
      data: dimensions.map((d) => (d.length > 1 ? { ys: [], low: [], high: [] } : { ys: [] })),
      percent: 0,
    }
    const groups: { from: number; steps: number[]; c: Config }[] = []
    let from = 0
    for (let t = 0; ; t = Math.min(last, t + stride)) {
      while (from + 1 < r.states.length && r.states[from + 1].t <= t) from++
      if (groups.at(-1)?.from !== from) groups.push({ from, steps: [], c: configAt(r, t) })
      groups.at(-1)!.steps.push(t)
      if (t === last) break
    }
    const states = r.states
    const w = traceWorker()
    let next = 0,
      paint = 0
    function advance() {
      // Amortize message overhead for full traces. Send a large checkpoint
      // alone and never combine segments from different training phases.
      const { c } = groups[next]
      const segments: TraceRequest['segments'] = []
      let bytes = 0
      while (next < groups.length && segments.length < 32) {
        const group = groups[next]
        const state = states[group.from]
        bytes += state.buf.byteLength
        if (group.c !== c || (segments.length && bytes > 2e6)) break
        segments.push({ state: { t: state.t, buf: state.buf }, steps: group.steps })
        next++
      }
      w.postMessage({ c, formulas, segments })
    }
    function fail(message: string) {
      set({ ...trace, error: message })
      w.terminate()
    }
    w.onerror = (e) => fail(e.message)
    w.onmessage = ({ data }) => {
      if ('error' in data) {
        fail(data.error)
        return
      }
      for (const { t, values } of data.rows) {
        let j = 0
        for (const s of trace.data) {
          for (const target of [s.ys, s.low, s.high]) {
            if (!target) continue
            const value = values[j++]
            if (typeof value === 'string') s.error = value
            else target[t] = value
          }
        }
      }
      trace.percent = (100 * next) / groups.length
      if (next === groups.length) {
        memo.set(r, { key, trace })
        set({ ...trace })
        w.terminate()
      } else {
        if (performance.now() - paint > 100) {
          paint = performance.now()
          set({ ...trace })
        }
        advance()
      }
    }
    advance()
    return () => w.terminate()
  }, [r, metrics, enabled, stride, last, r?.done, r?.cancelled])
  return result
}
