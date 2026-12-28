import { useMemo, useRef, useState } from 'react'
import { Graph as Layout, layout } from '@dagrejs/dagre'
import { Braces, Minus, Plus, Scan } from 'lucide-react'
import { type Metric } from './app/useTrace'
import { type View } from './engine'
import { fmt } from './format'
import { type Graph, type Tensor } from './graph'
import { Hint, Pick, mint, purple, useSize } from './plots'
import { type Run } from './run'
import { Details, shape } from './tensor'

const both = 'Value & gradient RMS'

function shade(color: string, rms: number | undefined, max: number) {
  const strength = Math.sqrt((rms || 0) / max) * 24
  return `color-mix(in srgb, ${color} ${strength}%, #202129)`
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
      graph.setNode(k, { width: 196, height: 58 })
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
    [mode, color] = useState(both),
    [zoom, scale] = useState(0.9)
  const { ref, w, h } = useSize()
  const map = useMemo(() => positions(graph, group === 'Layers'), [graph, group])
  const focus = graph.nodes[node] ?? graph.nodes[0]
  const selected = map.nodes.find((n) => n.values.includes(focus))
  const drag = useRef<number[]>([])
  let maxValue = 1e-12,
    maxGradient = 1e-12
  for (const s of view?.stats ?? []) {
    maxValue = Math.max(maxValue, s.v)
    maxGradient = Math.max(maxGradient, s.g)
  }
  return (
    <div className="inspector">
      <div className="pane graph">
        <div className="graph-head">
          <h3>Network graph</h3>
          <Hint text="Drag to pan. Each node shows the root mean square of its values (v) and loss gradients (∇), shaded independently. Layers show the last tensor in each group. Select a node to inspect individual entries." />
          <span className="spacer" />
          <Pick value={group} set={set} options={['Tensors', 'Layers']} label="Graph detail" />
          <Pick
            value={mode}
            set={color}
            options={[both, 'Value RMS', 'Gradient RMS']}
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
                  s = view?.stats[v.id]
                const title = p.values.length > 1 ? 'Layer ' + v.layer : v.name
                const valueColor = shade(purple, s?.v, maxValue)
                const gradientColor = shade(mint, s?.g, maxGradient)
                return (
                  <button
                    key={p.key}
                    className={'tensor-node ' + (p === selected ? 'selected' : '')}
                    style={{
                      width: p.width,
                      height: p.height,
                      left: p.x - p.width / 2,
                      top: p.y - p.height / 2,
                      background:
                        mode === both
                          ? `linear-gradient(100deg, ${valueColor} 20%, ${gradientColor} 80%)`
                          : mode === 'Value RMS'
                            ? valueColor
                            : gradientColor,
                    }}
                    onClick={() => select(v.id)}
                  >
                    <span>
                      <b title={title}>{title}</b>
                      <small>#{v.id}</small>
                      <small className="node-shape">{shape(v, run.c.batch)}</small>
                    </span>
                    <span className="mono">
                      {mode !== 'Gradient RMS' && (
                        <span className="node-value" title="Value RMS">
                          {mode === both ? 'v' : 'Value'} {fmt(s?.v, 3)}
                        </span>
                      )}
                      {mode !== 'Value RMS' && (
                        <span className="node-gradient" title="Gradient RMS">
                          {mode === both ? '∇' : 'Gradient'} {fmt(s?.g, 3)}
                        </span>
                      )}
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
