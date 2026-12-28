import { symbolFor, spectrum } from './observables'
import type { Metric } from './metrics'
import { ChartNoAxesCombined } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Graph as Layout, layout } from '@dagrejs/dagre'
import { type Graph, type Tensor, ops } from './graph'
import { type Run } from './run'
import type { View, Floats } from './engine'
import { fmt } from './config'
import {
  Braces,
  ChevronLeft,
  ChevronRight,
  Download,
  Minus,
  Plus,
  Scan,
  Pin,
  PinOff,
} from 'lucide-react'
import { download } from './controls'
import { Hint, Pick, mint, purple, useSize } from './plots'

function shape(p: Tensor, b: number) {
  return [p.op === 1 || p.op === 19 ? 0 : b, p.op !== 1 && p.rows === 1 ? 0 : p.rows, p.cols]
    .filter((x) => x > 0)
    .join(' × ')
}
function positions(g: Graph, summary: boolean) {
  const graph = new Layout()
    .setGraph({
      rankdir: 'TB',
      nodesep: 26,
      ranksep: 30,
      marginx: 15,
      marginy: 15,
      ranker: 'longest-path',
    })
    .setDefaultEdgeLabel(() => ({}))
  const id = (t: Tensor) => String(summary && t.layer > 0 && t.id <= g.output ? 'L' + t.layer : t.id)
  const contents = new Map<string, Tensor[]>()
  for (const t of g.nodes) {
    const k = id(t)
    if (!contents.has(k)) {
      contents.set(k, [])
      graph.setNode(k, { width: 183, height: 58 })
    }
    contents.get(k)!.push(t)
    for (const src of t.from) {
      const parent = id(g.nodes[src])
      if (parent !== k) graph.setEdge(parent, k)
    }
  }
  layout(graph)
  return {
    width: graph.graph().width!,
    height: graph.graph().height!,
    nodes: graph.nodes().map((key) => ({ key, ...graph.node(key), values: contents.get(key)! })),
    edges: graph.edges().map((e) => ({ from: e.v, to: e.w, points: graph.edge(e).points })),
  }
}
function Heat({
  values,
  cols,
  pick,
  idx,
}: {
  values: Floats
  cols: number
  pick: (i: number) => void
  idx: number
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const rows = values.length / cols
  useEffect(() => {
    const c = ref.current!,
      ctx = c.getContext('2d')!
    const w = Math.min(cols, 600),
      h = Math.min(rows, 600)
    c.width = w
    c.height = h
    let max = 1e-12
    for (let j = 0; j < values.length; j++) max = Math.max(max, Math.abs(values[j]))
    const img = ctx.createImageData(w, h)
    for (let i = 0; i < w * h; i++) {
      const v =
          values[Math.floor((Math.floor(i / w) * rows) / h) * cols + Math.floor(((i % w) * cols) / w)],
        a = Math.sqrt(Math.abs(v) / max)
      const rgb = v > 0 ? [81, 227, 194] : [185, 145, 255]
      for (let j = 0; j < 3; j++) img.data[4 * i + j] = 28 + (rgb[j] - 28) * a
      img.data[4 * i + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [values, cols, rows])
  return (
    <div className="tensorfield">
      <canvas
        aria-label="Tensor heatmap"
        ref={ref}
        onPointerDown={(e) => {
          const b = e.currentTarget.getBoundingClientRect()
          pick(
            Math.min(cols - 1, Math.floor(((e.clientX - b.left) / b.width) * cols)) +
              Math.min(rows - 1, Math.floor(((e.clientY - b.top) / b.height) * rows)) * cols,
          )
        }}
      />
      <div
        style={{
          left: (((idx % cols) + 0.5) / cols) * 100 + '%',
          top: ((Math.floor(idx / cols) + 0.5) / rows) * 100 + '%',
        }}
      />
    </div>
  )
}
function stats(a: Floats) {
  let min = Infinity,
    max = -Infinity,
    sum = 0,
    squares = 0,
    zeros = 0
  for (let i = 0; i < a.length; i++) {
    const v = a[i]
    min = Math.min(v, min)
    max = Math.max(v, max)
    sum += v
    squares += v * v
    if (!v) zeros++
  }
  const mean = sum / a.length
  return [
    mean,
    Math.sqrt(Math.max(0, squares / a.length - mean * mean)),
    Math.sqrt(squares / a.length),
    Math.sqrt(squares),
    min,
    max,
    (100 * zeros) / a.length,
  ]
}
// Bound temporary strings and give the UI a chance to paint during large exports.
async function exportTensor(name: string, data: Record<string, Floats>) {
  const columns = Object.values(data)
  const parts: BlobPart[] = [['index', ...Object.keys(data)].join(',') + '\n']
  for (let first = 0; first < columns[0].length; first += 8192) {
    const block = []
    for (let i = first; i < Math.min(columns[0].length, first + 8192); i++) {
      block.push([i, ...columns.map((v) => v[i])].join(','))
    }
    parts.push(new Blob([block.join('\n'), '\n']))
    if (first % 65536 === 0 && columns[0].length > 65536)
      await new Promise((resolve) => setTimeout(resolve, 0))
  }
  download(name, new Blob(parts, { type: 'text/csv' }))
}
function Details({
  node,
  run,
  view,
  g,
  select,
  track,
}: {
  node: Tensor
  run: Run
  view: View
  g: Graph
  select: (i: number) => void
  track: (m: Metric) => void
}) {
  const [mode, set] = useState('Value'),
    [index, pick] = useState(0),
    [pinned, pin] = useState<{ t: number; data: Floats }>(),
    [table, setTable] = useState(false)
  const data: Record<string, Floats> = { Value: view.v, Gradient: view.g }
  const [exporting, setExporting] = useState(false)
  if (view.master) data['Master weight'] = view.master
  if (view.m && ['SGD', 'AdamW', 'Custom'].includes(run.c.optimizer)) data['Momentum'] = view.m
  if (view.s && ['AdamW', 'RMSProp', 'AdaGrad'].includes(run.c.optimizer)) data['Second moment'] = view.s
  for (const edge of view.edges) data['Via #' + edge.id + ' · ' + (edge.side + 1)] = edge.value
  const arr = data[mode] ?? view.v
  const symbol = symbolFor(node)
  const edge = mode.match(/Via #(\d+) · (\d+)/)
  const expr = edge
    ? 'edge(' + symbol + ', ' + edge[1] + ', ' + (+edge[2] - 1) + ')'
    : mode === 'Value'
      ? symbol
      : (mode === 'Gradient'
          ? 'grad'
          : mode === 'Momentum'
            ? 'momentum'
            : mode === 'Master weight'
              ? 'master'
              : 'second') +
        '(' +
        symbol +
        ')'
  const desc = useMemo(() => stats(arr), [arr])
  const hist = useMemo(() => {
    const buckets = Array<number>(32).fill(0),
      span = desc[5] - desc[4]
    for (const v of arr) {
      if (Number.isFinite(v))
        buckets[span === 0 ? 16 : Math.min(31, Math.floor((32 * (v - desc[4])) / span))]++
    }
    return buckets
  }, [arr, desc])
  const cols = node.cols,
    idx = Math.max(0, Math.min(arr.length - 1, index)),
    example = Math.floor(idx / (cols * node.rows))
  const row = Math.floor(idx / cols),
    col = idx % cols
  const saved = run.rows.find((r) => r.t === view.t)?.loss
  const isGPU = view.source === 'WebGPU'
  const drift = Math.abs((saved ?? view.loss) - view.loss)
  const source = isGPU
    ? 'WASM reconstruction'
    : view.from === view.t
      ? 'Recorded state'
      : 'Replayed from ' + view.from
  const line = run.c.batch === 1 ? 'sample' : 'batch'
  return (
    <>
      <div className="tensor-title">
        <h2>{node.name}</h2>
        <span className="dim">
          #{node.id} · {ops[node.op]}
        </span>
        <span className="spacer" />
        <button
          title={exporting ? 'Preparing CSV' : 'Export tensor'}
          disabled={exporting}
          className="icon"
          onClick={async () => {
            setExporting(true)
            try {
              await exportTensor('tensor-' + node.id + '-' + view.t + '.csv', data)
            } finally {
              setExporting(false)
            }
          }}
        >
          <Download />
        </button>
      </div>
      <p className="dim mono">
        [{shape(node, run.c.batch)}] · {arr instanceof Float64Array ? 'FP64' : 'FP32'} · step {view.t}
      </p>
      <div className="tensor-toolbar">
        <Pick
          label="Tensor signal"
          options={Object.keys(data)}
          value={mode}
          set={(x) => {
            set(x)
            pin(undefined)
          }}
        />
        <button className="link" onClick={() => setTable(!table)}>
          {table ? 'Heatmap' : 'Raw values'}
        </button>
        <button
          className="icon"
          title={pinned ? 'Unpin reference' : 'Pin tensor at this step'}
          onClick={() => pin(pinned ? undefined : { t: view.t, data: arr.slice() })}
        >
          {pinned ? <PinOff /> : <Pin />}
        </button>
      </div>
      {table ? (
        <table className="raw">
          <thead>
            <tr>
              <th>Index</th>
              <th>Value</th>
              <th>{mode === 'Value' ? 'Gradient' : mode}</th>
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: Math.min(8, arr.length - idx) }, (_, i) => (
              <tr key={i}>
                <td>{idx + i}</td>
                <td>{fmt(view.v[idx + i], 7)}</td>
                <td>{fmt((mode === 'Value' ? view.g : arr)[idx + i], 7)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <Heat values={arr} cols={cols} idx={idx} pick={pick} />
      )}
      <div className="element">
        <button
          title="Previous entry"
          className="icon"
          onClick={() => pick(Math.max(0, idx - (table ? 8 : 1)))}
        >
          <ChevronLeft />
        </button>
        <input
          aria-label="Flat tensor index"
          type="number"
          min="0"
          max={arr.length - 1}
          value={idx}
          onChange={(e) => pick(Math.trunc(+e.target.value))}
        />
        <button
          className="icon"
          title="Next entry"
          onClick={() => pick(Math.min(arr.length - 1, idx + (table ? 8 : 1)))}
        >
          <ChevronRight />
        </button>
        <span className="spacer" />
        <b className="mono">{fmt(arr[idx], 8)}</b>
      </div>
      <p className="dim">
        Row {row} · column {col}
        {node.op !== 1 && node.op !== 19 ? ' · ' + line + ' example #' + view.ids[example] : ''}
      </p>
      <div className="track-tools">
        <button
          className="link"
          onClick={() =>
            track({
              name: node.name + ' · ' + mode + ' [' + idx + ']',
              expr: 'at(' + expr + ', ' + idx + ')',
            })
          }
        >
          <ChartNoAxesCombined />
          Track entry
        </button>
        <button
          className="link"
          onClick={() => track({ name: node.name + ' · ' + mode + ' norm', expr: 'norm(' + expr + ')' })}
        >
          Track norm
        </button>
        <button
          className="link"
          onClick={() =>
            track({
              name: node.name + ' · ' + mode + ' distribution',
              expr: 'distribution(' + expr + ')',
            })
          }
        >
          Distribution
        </button>
      </div>
      {pinned && (
        <p className="pin">
          Δ vs step {pinned.t} <b>{fmt(arr[idx] - pinned.data[idx], 7)}</b>
        </p>
      )}
      <details className="hist">
        <summary>Distribution · {arr.length.toLocaleString()} entries</summary>
        <div>
          {hist.map((n, i) => (
            <i
              key={i}
              style={{ height: (100 * n) / Math.max(1, ...hist) + '%' }}
              title={n + ' entries'}
            />
          ))}
        </div>
        <span>
          <small>{fmt(desc[4])}</small>
          <small>{fmt(desc[5])}</small>
        </span>
      </details>
      {node.cols > 1 && arr.length / node.cols > 1 && <Spectrum a={arr} cols={node.cols} />}
      <div className="stats">
        {['Mean', 'Std dev', 'RMS', 'L2 norm', 'Min', 'Max', 'Zeros'].map((label, i) => (
          <div key={i}>
            <small>{label}</small>
            <b>
              {fmt(desc[i], 5)}
              {i === 6 ? '%' : ''}
            </b>
          </div>
        ))}
      </div>
      {node.op === 2 && (
        <details>
          <summary>Contraction terms</summary>
          <p className="dim">Sum of {g.nodes[node.from[0]].cols} products for this element</p>
          <div className="terms">
            {Array.from({ length: g.nodes[node.from[0]].cols }, (_, i) => (
              <span key={i}>
                {view.operands ? (
                  fmt(view.operands[0][row * g.nodes[node.from[0]].cols + i], 5) +
                  ' × ' +
                  fmt(view.operands[1][i * cols + col], 5) +
                  ' = ' +
                  fmt(
                    view.operands[0][row * g.nodes[node.from[0]].cols + i] *
                      view.operands[1][i * cols + col],
                    6,
                  )
                ) : (
                  <>
                    #{node.from[0]}[{row},{i}] × #{node.from[1]}[{i},{col}]
                  </>
                )}
              </span>
            ))}
          </div>
        </details>
      )}
      <div className="node-links">
        {node.from.map((a, i) => (
          <button className="link" key={i} onClick={() => select(a)}>
            ← #{a} {g.nodes[a].name}
          </button>
        ))}
      </div>
      <div className="source">
        {source} ·{' '}
        {isGPU || view.from !== view.t ? 'loss drift ' + drift.toExponential(2) : 'WASM evaluation'}
      </div>
    </>
  )
}
export function Inspector({
  graph,
  run,
  step,
  node,
  select,
  track,
  view,
  open,
}: {
  graph: Graph
  run: Run
  step: number
  node: number
  select: (i: number) => void
  track: (m: Metric) => void
  view?: View
  open: () => void
}) {
  const [group, set] = useState('Tensors'),
    [mode, color] = useState('Value RMS'),
    [zoom, scale] = useState(0.9)
  const { ref, w, h } = useSize()
  const map = useMemo(() => positions(graph, group === 'Layers'), [graph, group])
  const focus = graph.nodes[node] ?? graph.nodes[0]
  const selected = map.nodes.find((n) => n.values.includes(focus))
  const drag = useRef<number[]>([])
  const max = Math.max(1e-12, ...(view?.stats ?? []).map((v) => (mode === 'Value RMS' ? v.v : v.g)))
  return (
    <div className="inspector">
      <div className="pane graph">
        <div className="graph-head">
          <h3>Network graph</h3>
          <Hint text="Drag to pan. Select a tensor to inspect its current signal and adjoint. The color scale follows RMS across nodes." />
          <span className="spacer" />
          <Pick value={group} set={set} options={['Tensors', 'Layers']} label="Graph detail" />
          <Pick
            value={mode}
            set={color}
            options={['Value RMS', 'Gradient RMS']}
            label="Graph coloring"
          />
          <button className="icon" title="Edit graph" onClick={open}>
            <Braces />
          </button>
        </div>
        <div
          className="graph-scroll"
          ref={ref}
          onPointerDown={(e) => {
            if ((e.target as HTMLElement).closest('button')) return
            const el = e.currentTarget
            el.setPointerCapture(e.pointerId)
            drag.current = [el.scrollLeft, el.scrollTop, e.clientX, e.clientY]
          }}
          onPointerMove={(e) => {
            const el = e.currentTarget
            if (el.hasPointerCapture(e.pointerId)) {
              const [x, y, a, b] = drag.current
              el.scrollTo(x + a - e.clientX, y + b - e.clientY)
            }
          }}
        >
          <div className="graph-area" style={{ width: map.width * zoom, height: map.height * zoom }}>
            <div
              style={{
                width: map.width,
                height: map.height,
                transform: 'scale(' + zoom + ')',
                transformOrigin: 'top left',
                position: 'absolute',
              }}
            >
              <svg width={map.width} height={map.height}>
                <defs>
                  <marker
                    id="arrow"
                    viewBox="0 0 10 10"
                    markerWidth="6"
                    markerHeight="6"
                    refX="9"
                    refY="5"
                    orient="auto"
                  >
                    <path d="M0 0L10 5L0 10Z" fill="#8b8a9a" />
                  </marker>
                </defs>
                {map.edges.map((e, i) => (
                  <polyline
                    key={i}
                    points={e.points.map((p: { x: number; y: number }) => p.x + ',' + p.y).join(' ')}
                    markerEnd="url(#arrow)"
                    stroke={
                      selected && (e.from === selected.key || e.to === selected.key) ? purple : '#595b6a'
                    }
                    fill="none"
                    strokeWidth="1.4"
                  />
                ))}
              </svg>
              {map.nodes.map((p) => {
                const v = p.values.at(-1)!,
                  s = view?.stats[v.id],
                  value = mode === 'Value RMS' ? s?.v : s?.g
                const title = p.values.length > 1 ? 'Layer ' + v.layer : v.name
                return (
                  <button
                    key={p.key}
                    className={'tensor-node ' + (p === selected ? 'selected' : '')}
                    style={{
                      width: p.width,
                      height: p.height,
                      left: p.x - p.width / 2,
                      top: p.y - p.height / 2,
                      background: `color-mix(in srgb,${mode === 'Value RMS' ? purple : mint} ${Math.sqrt((value || 0) / max) * 28}%,#202129)`,
                    }}
                    onClick={() => select(v.id)}
                  >
                    <span>
                      <b>{title}</b>
                      <small>#{v.id}</small>
                    </span>
                    <span>
                      <small>{shape(v, run.c.batch)}</small>
                      <span className="mono" style={{ color: mode === 'Value RMS' ? purple : mint }}>
                        {fmt(value, 3)}
                      </span>
                    </span>
                  </button>
                )
              })}
            </div>
          </div>
        </div>
        <div className="zoom">
          <button className="icon" title="Zoom out" onClick={() => scale(Math.max(0.1, zoom - 0.1))}>
            <Minus />
          </button>
          <button onClick={() => scale(1)}>{Math.round(100 * zoom)}%</button>
          <button className="icon" title="Zoom in" onClick={() => scale(Math.min(2, zoom + 0.1))}>
            <Plus />
          </button>
          <button
            className="icon"
            title="Fit graph"
            onClick={() => scale(Math.min(1.5, w / map.width, h / map.height))}
          >
            <Scan />
          </button>
        </div>
      </div>
      <div className="pane tensor">
        <div className="graph-head">
          <h3>Tensor inspector</h3>
          <span className="spacer" />
          <span className="dim">{graph.nodes.length} tensors</span>
        </div>
        <div className="tensor-body">
          <select value={focus.id} aria-label="Inspect tensor" onChange={(e) => select(+e.target.value)}>
            {graph.nodes.map((p) => (
              <option key={p.id} value={p.id}>
                #{p.id} · {p.name} [{shape(p, run.c.batch)}]
              </option>
            ))}
          </select>
          {view?.node === focus.id && view.t !== step && <small>Evaluating step {step}…</small>}
          {view?.node === focus.id ? (
            <Details
              key={focus.id}
              node={focus}
              run={run}
              g={graph}
              view={view}
              select={select}
              track={track}
            />
          ) : (
            <p>Evaluating step {step}…</p>
          )}
        </div>
      </div>
    </div>
  )
}

function Spectrum({ a, cols }: { a: Floats; cols: number }) {
  const [open, toggle] = useState(false)
  const result = useMemo(() => {
    if (!open) return
    // Keep expensive spectra in the dedicated trace worker.
    const n = Math.min(a.length / cols, cols)
    if (a.length * n > 1e6 || n > 256) return 'Use a singular_values formula in Metrics for this matrix.'
    return spectrum(a, cols)
  }, [a, cols, open])
  return (
    <details className="hist" onToggle={(e) => toggle(e.currentTarget.open)}>
      <summary>Singular values</summary>
      {typeof result === 'string' ? (
        <p>{result}</p>
      ) : (
        result && (
          <>
            <div>
              {Array.from(result, (v, i) => (
                <i
                  key={i}
                  style={{ height: (100 * v) / (result[0] || 1) + '%' }}
                  title={'σ' + (i + 1) + ' = ' + fmt(v, 8)}
                />
              ))}
            </div>
            <span>
              <small>σ₁ {fmt(result[0], 6)}</small>
              <small>
                σ{result.length} {fmt(result.at(-1), 6)}
              </small>
            </span>
          </>
        )
      )}
    </details>
  )
}
