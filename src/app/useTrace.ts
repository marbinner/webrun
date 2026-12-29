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
type CachedTrace = { key: string; trace: Trace }
const pinnedMemo = new WeakMap<Run, CachedTrace>()
const updateMemo = new WeakMap<Run, CachedTrace>()
export function useTrace(
  r: Run | undefined,
  metrics: Metric[],
  stride: number,
  enabled: boolean,
  updates = false,
) {
  const [result, publish] = useState<{ run: Run; metrics: Metric[]; trace: Trace }>()
  const last = r?.rows.at(-1)?.t ?? 0
  useEffect(() => {
    publish(undefined)
    if (!r || !enabled || !metrics.length || !r.states.length || (!r.done && !r.cancelled)) return
    const set = (trace: Trace) => publish({ run: r, metrics, trace })
    // Dashboard update traces show the transition ending at the plotted
    // step. Never manufacture an extra update after training has finished.
    const end = updates ? last - 1 : last
    if (end < 0) return
    const memo = updates ? updateMemo : pinnedMemo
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
    for (let t = 0; ; t = Math.min(end, t + stride)) {
      while (from + 1 < r.states.length && r.states[from + 1].t <= t) from++
      if (groups.at(-1)?.from !== from) groups.push({ from, steps: [], c: configAt(r, t) })
      groups.at(-1)!.steps.push(t)
      if (t === end) break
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
        const following = states[group.from + 1]
        const after =
          updates && following?.t === state.t + 1 ? { t: following.t, buf: following.buf } : undefined
        bytes += state.buf.byteLength + (after?.buf.byteLength ?? 0)
        if (group.c !== c || (segments.length && bytes > 2e6)) break
        segments.push({ state: { t: state.t, buf: state.buf }, steps: group.steps, after })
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
            else target[updates ? t + 1 : t] = updates && value == null ? NaN : value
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
  }, [r, metrics, enabled, stride, last, r?.done, r?.cancelled, updates])
  // Changing the selected formulas can move a metric to a different index.
  // Never display the previous array under the new labels, even for one frame.
  return result?.run === r && result?.metrics === metrics ? result.trace : undefined
}
