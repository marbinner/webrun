import { Board } from './board'
import { useEffect, useMemo, useState } from 'react'
import {
  Download,
  Pin,
  Plus,
  Trash2,
  ArrowRight,
  ChartNoAxesCombined,
  SlidersHorizontal,
} from 'lucide-react'
import type { Graph, Tensor } from './graph'
import { type Run, runName } from './run'
import { parseMetric, symbolFor } from './observables'
import { download, Modal } from './controls'
import { Plot, palette, mint, Pick } from './plots'
import { type Config } from './config'

export type Metric = { name: string; expr: string }
type Result = {
  ys: (number | undefined)[]
  low?: (number | undefined)[]
  high?: (number | undefined)[]
  error?: string
}
function expandMetric(expr: string) {
  const inner = expr.trim().match(/^distribution\((.+)\)$/)?.[1]
  return inner ? [0.5, 0.1, 0.9].map((q) => 'quantile(' + inner + ', ' + q + ')') : [expr]
}
type Trace = { data: Result[]; percent: number; error?: string }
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
      if (groups.at(-1)?.from !== from)
        groups.push({ from, steps: [], c: r.ancestry?.find((a) => t < a.stop)?.c ?? r.c })
      groups.at(-1)!.steps.push(t)
      if (t === last) break
    }
    const w = new Worker(new URL('./trace.ts', import.meta.url), { type: 'module' })
    let next = 0,
      paint = 0
    function advance() {
      const { from, steps, c } = groups[next]
      w.postMessage({ c, formulas, state: r!.states[from], steps })
    }
    function fail(message: string) {
      set({ ...trace, error: message })
      w.terminate()
    }
    w.onerror = (e) => fail(e.message)
    w.onmessage = ({ data }) => {
      if (data.error) {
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
      next++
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

export function recipes(p: Tensor, c: Config): Metric[] {
  const x = symbolFor(p),
    weight = p.op === 1
  const all = [
    { name: 'Gradient norm', expr: `norm(grad(${x}))` },
    { name: 'Value RMS', expr: `rms(${x})` },
    { name: 'Gradient to weight ratio', expr: `norm(grad(${x})) / norm(${x})` },
    { name: 'Largest singular value', expr: `max(singular_values(${x}))` },
    { name: 'Value distribution', expr: 'distribution(' + x + ')' },
    { name: 'Gradient distribution', expr: 'distribution(grad(' + x + '))' },
    { name: 'Value spread', expr: `std(${x})` },
    { name: '95th percentile', expr: `quantile(${x}, 0.95)` },
    { name: 'First entry', expr: `at(${x}, 0)` },
  ]
  if (!weight) all.splice(2, 1)
  else {
    all.splice(
      2,
      0,
      { name: 'Relative update', expr: `norm(update(${x})) / norm(${x})` },
      { name: 'Updates below one ULP', expr: `fraction(abs(update(${x})) < ulp(${x}))` },
      { name: 'First example gradient', expr: `norm(samplegrad(${x}, 0))` },
    )
    if (['AdamW', 'SGD', 'Custom'].includes(c.optimizer))
      all.splice(3, 0, { name: 'Momentum alignment', expr: `cosine(grad(${x}), momentum(${x}))` })
  }
  return all
}
export function MetricEditor({
  g,
  c,
  initial,
  add,
  close,
}: {
  g: Graph
  c: Config
  initial?: Metric
  add: (m: Metric) => void
  close: () => void
}) {
  const selected = initial?.expr.match(/\b(?:T|W|b)\d+\b/)?.[0]
  const [p, choose] = useState(
    g.nodes.find((n) => symbolFor(n) === selected || 'T' + n.id === selected) ?? g.params[0],
  )
  const [metric, change] = useState(initial ?? recipes(p, c)[0])
  const [err, error] = useState('')
  function save() {
    try {
      for (const expression of expandMetric(metric.expr)) parseMetric(expression, g)
      if (!metric.name.trim()) throw Error('Give the chart a name.')
      add({ name: metric.name.trim(), expr: metric.expr.trim() })
      close()
    } catch (e) {
      error(String(e))
    }
  }
  return (
    <Modal name="Track a metric" close={close} wide>
      <div className="dialog-body">
        <label className="fieldbox">
          Tensor
          <select
            aria-label="Metric tensor"
            value={p.id}
            onChange={(e) => {
              const q = g.nodes[+e.target.value]
              choose(q)
              change(recipes(q, c)[0])
            }}
          >
            {g.nodes.map((p) => (
              <option key={p.id} value={p.id}>
                {symbolFor(p)}
                {symbolFor(p) === p.name ? '' : ' · ' + p.name} · {p.rows} × {p.cols}
              </option>
            ))}
          </select>
        </label>
        <div className="recipe-list">
          {recipes(p, c).map((m) => (
            <button
              key={m.name}
              onClick={() => change(m)}
              className={'secondary ' + (metric.expr === m.expr ? 'highlight' : '')}
            >
              {m.name}
            </button>
          ))}
        </div>
        <label className="fieldbox">
          Chart name
          <input
            value={metric.name}
            maxLength={60}
            onChange={(e) => change({ ...metric, name: e.target.value })}
          />
        </label>
        <label className="fieldbox">
          Formula
          <input
            aria-label="Metric formula"
            className="mono"
            value={metric.expr}
            onChange={(e) => change({ ...metric, expr: e.target.value })}
            onKeyDown={(e) => {
              if (e.key === 'Enter') save()
            }}
          />
        </label>
        <details className="reference">
          <summary>Formula reference</summary>
          <p>
            Use W1 and b1 for parameters or T6 for graph tensor #6. Read grad, momentum, second, master
            or edge(T6, 8, 0) for a consumer and its zero-based input slot.
          </p>
          <p>
            Use at(W1, 0) for an entry or samplegrad(W1, 0) for the first example’s gradient before batch
            averaging. Example positions follow the current minibatch.
          </p>
          <p>
            update(W1) is the proposed signed change. stored_update(W1) is the visible change after
            rounding. Both preview one update at the selected state, including the final state. ulp(W1)
            gives the spacing of its storage format.
          </p>
          <p>
            Combine + − * / &lt; &gt; with abs, mean, min, max, std, norm, rms, quantile, fraction,
            cosine and singular_values. Use distribution(W1) for three percentile curves. End other
            formulas with a scalar. Undefined ratios are skipped.
          </p>
        </details>
        {err && <span className="error">{err}</span>}
      </div>
      <div className="dialog-footer">
        <button onClick={close}>Cancel</button>
        <button className="primary" onClick={save}>
          <Pin />
          Pin chart
        </button>
      </div>
    </Modal>
  )
}
interface Props {
  run: Run
  other?: Run
  metrics: Metric[]
  set: (v: Metric[]) => void
  trace?: Trace
  reference?: Trace
  step: number
  go: (t: number) => void
  stride: number
  sample: (n: number) => void
  edit: (m?: Metric) => void
  g: Graph
  openGraph: () => void
}
export function Metrics({
  run,
  other,
  metrics,
  set,
  trace,
  reference,
  step,
  go,
  stride,
  sample,
  edit,
  g,
  openGraph,
}: Props) {
  const [hover, onHover] = useState<number>()
  const [comparison, setComparison] = useState('Overlay')
  const total = Math.max(run.c.steps, other?.c.steps ?? 0)
  const strideOptions = useMemo(
    () => [...new Set([1, 2, 5, 10, 25, 50, 100, 250, stride])].sort((a, b) => a - b).map(String),
    [stride],
  )
  function exportSeries() {
    const rows = [
      'run,step,' +
        metrics
          .flatMap((m) => expandMetric(m.expr))
          .map((expr) => '"' + expr.replaceAll('"', '""') + '"')
          .join(','),
    ]
    for (const [r, t] of [
      [run, trace],
      [other, reference],
    ] as const) {
      if (!r || !t) continue
      const end = r.rows.at(-1)?.t ?? 0
      for (let i = 0; ; i = Math.min(i + stride, end)) {
        rows.push(
          [
            r.id,
            i,
            ...t.data.flatMap((s) => (s.low ? [s.ys[i], s.low[i], s.high?.[i]] : [s.ys[i]])),
          ].join(','),
        )
        if (i === end) break
      }
    }
    download('observables.csv', rows.join('\n'))
  }
  const first = g.params[0]
  return (
    <div className="metrics-body">
      <div className="metrics-actions">
        <h2>Pinned metrics</h2>
        <div className="spacer" />
        {other && (
          <Pick
            value={comparison}
            label="Compare metrics"
            options={['Overlay', 'Difference']}
            set={setComparison}
          />
        )}
        <span className="frequency">
          Every{' '}
          <Pick
            label="Sample every"
            value={String(stride)}
            options={strideOptions}
            set={(x) => sample(+x)}
          />{' '}
          steps
        </span>
        <button
          className="icon"
          title="Export metrics"
          disabled={!trace || trace.percent < 100 || (!!other && reference?.percent !== 100)}
          onClick={exportSeries}
        >
          <Download />
        </button>
        <button className="primary" onClick={() => edit()}>
          <Plus />
          Add metric
        </button>
      </div>
      <p className="metric-note">
        {run.done || run.cancelled
          ? 'Recomputed in WASM from saved states. GPU trajectories may differ.'
          : 'Charts are computed when training stops.'}{' '}
        {trace && trace.percent < 100 ? 'Computing ' + Math.floor(trace.percent) + '%' : ''}
      </p>
      {trace?.error && <span className="error">{trace.error}</span>}
      {reference?.error && <span className="error">{reference.error}</span>}
      {!metrics.length ? (
        <div className="metric-intro pane">
          <ChartNoAxesCombined />
          <h2>Follow a tensor over time</h2>
          <p>
            Pin a chart for the first weight matrix or select any tensor in Graph. Compare runs on the
            same timeline.
          </p>
          <div className="suggestions">
            {recipes(first, run.c)
              .filter((m) =>
                [
                  'Gradient to weight ratio',
                  'Momentum alignment',
                  'Relative update',
                  'Updates below one ULP',
                ].includes(m.name),
              )
              .map((m) => (
                <button key={m.name} onClick={() => set([m])}>
                  <b>{m.name}</b>
                  <span className="mono">{m.expr}</span>
                  <Plus />
                </button>
              ))}
          </div>
          <button className="link" onClick={openGraph}>
            Choose a tensor in Graph <ArrowRight />
          </button>
        </div>
      ) : (
        <Board
          name="metric-grid"
          items={metrics.map((m, i) => {
            const a = trace?.data[i],
              b = reference?.data[i]
            const band = expandMetric(m.expr).length > 1
            const distribution = band && !other
            const tip = band
              ? m.expr + (other ? ' · comparing medians' : ' · 10th, 50th and 90th percentiles')
              : m.expr
            return {
              id: m.expr,
              content: (
                <div className="metric-item">
                  <Plot
                    title={m.name}
                    info={tip}
                    t={step}
                    hover={hover}
                    onHover={onHover}
                    steps={total}
                    select={go}
                    series={
                      distribution
                        ? [
                            { name: 'Median', ys: a?.ys ?? [], color: palette[0] },
                            { name: 'P10', ys: a?.low ?? [], color: palette[1] },
                            { name: 'P90', ys: a?.high ?? [], color: palette[2] },
                          ]
                        : comparison === 'Difference' && other
                          ? [
                              {
                                name: runName(run.id) + ' − ' + runName(other.id),
                                color: palette[i % palette.length],
                                ys: (a?.ys ?? []).map((v, i) =>
                                  v == null || b?.ys[i] == null ? undefined : v - b.ys[i]!,
                                ),
                              },
                            ]
                          : [
                              {
                                name: runName(run.id),
                                color: palette[i % palette.length],
                                ys: a?.ys ?? [],
                              },
                              ...(other
                                ? [
                                    {
                                      name: runName(other.id),
                                      color: palette[i % palette.length] === mint ? palette[0] : mint,
                                      ys: b?.ys ?? [],
                                      dash: true,
                                    },
                                  ]
                                : []),
                            ]
                    }
                    action={
                      <>
                        <button className="icon" title="Edit metric" onClick={() => edit(m)}>
                          <SlidersHorizontal />
                        </button>
                        <button
                          className="icon"
                          title="Unpin chart"
                          onClick={() => set(metrics.filter((v) => v !== m))}
                        >
                          <Trash2 />
                        </button>
                      </>
                    }
                  />
                  <small title={m.expr} className={'mono ' + (a?.error || b?.error ? 'error' : '')}>
                    {a?.error || b?.error || (band && other ? m.expr + ' · medians' : m.expr)}
                  </small>
                </div>
              ),
            }
          })}
        />
      )}
    </div>
  )
}
