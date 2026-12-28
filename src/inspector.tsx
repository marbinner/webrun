import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  Braces,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  LocateFixed,
  Minus,
  Plus,
  Scan,
} from 'lucide-react'
import { useKeys } from './app/shortcuts'
import type { Metric } from './app/useTrace'
import type { View } from './engine'
import { fmt } from './format'
import type { Graph, Tensor } from './graph'
import {
  cardHeight,
  cardWidth,
  graphLayout,
  operation,
  role,
  roles,
  tensorName,
  type GraphMap,
} from './graphLayout'
import { Hint, Pick, useSize } from './plots'
import type { Run } from './run'
import { Details } from './tensor'
import { Glyph, shape } from './tensorIdentity'

const both = 'Value & gradient RMS'
const directions = ['normal', 'incoming', 'outgoing'] as const

function Wires({ map, active }: { map: GraphMap; active: number }) {
  return (
    <svg className="graph-wires" width={map.width} height={map.height} aria-hidden="true">
      <defs>
        {directions.map((d) => (
          <marker
            key={d}
            id={'arrow-' + d}
            viewBox="0 0 10 10"
            markerWidth="5"
            markerHeight="5"
            refX="9"
            refY="5"
            orient="auto"
          >
            <path d="M0 0L10 5L0 10Z" className={d} fill="currentColor" />
          </marker>
        ))}
      </defs>
      {map.wires.map(({ from, to, path, skip }) => {
        const direction = to === active ? 'incoming' : from === active ? 'outgoing' : 'normal'
        return (
          <path
            key={from + '-' + to}
            d={path}
            className={direction}
            stroke="currentColor"
            fill="none"
            strokeWidth={direction === 'normal' ? 1.5 : 2.3}
            strokeDasharray={skip && direction === 'normal' ? '5 3' : undefined}
            markerEnd={'url(#arrow-' + direction + ')'}
          />
        )
      })}
    </svg>
  )
}

function stageLabel(band: GraphMap['bands'][number], narrow: boolean, summary: boolean) {
  return (
    <div
      className="stage-label"
      style={{
        width: cardWidth,
        height: narrow && !summary ? 18 : cardHeight,
        top: narrow && !summary ? -13 : 7,
        ...(summary || narrow ? { left: 10 } : { right: 10 }),
      }}
    >
      <b>{band.caption}</b>
      <span>{band.detail}</span>
    </div>
  )
}

function Diagram({
  map,
  g,
  batch,
  mode,
  zoom,
  view,
  focus,
  select,
  narrow,
  summary,
}: {
  map: GraphMap
  g: Graph
  batch: number
  mode: string
  zoom: number
  view?: View
  focus: Tensor
  select: (id: number) => void
  narrow: boolean
  summary: boolean
}) {
  const [hover, setHover] = useState<number>()
  const selected = map.byId.get(focus.id)!
  const active = hover ?? selected.tensor.id
  let max = 0
  if (mode !== both)
    for (const { tensor } of map.cards) {
      const row = view?.stats[tensor.id]
      const n = mode === 'Value RMS' ? row?.v : row?.g
      if (n && Number.isFinite(n)) max = Math.max(max, n)
    }
  return (
    <div
      className="graph-area"
      style={{ width: map.width * zoom, height: map.height * zoom }}
      onMouseLeave={() => setHover(undefined)}
    >
      <div
        className={'diagram' + (narrow ? ' narrow' : '') + (summary ? ' summary' : '')}
        style={{ width: map.width, height: map.height, transform: 'scale(' + zoom + ')' }}
      >
        {map.bands.map((band) => (
          <div
            className="layer-band"
            key={band.layer}
            style={{ top: band.y, width: map.bodyWidth - 24, height: band.height }}
          >
            {stageLabel(band, narrow, summary)}
          </div>
        ))}
        <Wires map={map} active={active} />
        {map.cards.map((card) => {
          const p = card.tensor,
            s = view?.stats[p.id]
          const group = card.members.length > 1
          const value = mode === 'Value RMS' ? s?.v : s?.g
          const strength = max && value && Number.isFinite(value) ? Math.sqrt(value / max) * 35 : 0
          const label = group ? 'Layer ' + p.layer + ' output' : operation(g, p)
          return (
            <button
              key={p.id}
              className="tensor-node"
              data-role={role(g, p)}
              data-tensor={p.id}
              aria-pressed={card === selected}
              style={{
                width: cardWidth,
                height: cardHeight,
                left: card.x,
                top: card.y,
                background:
                  mode === both
                    ? undefined
                    : `color-mix(in srgb, ${mode === 'Value RMS' ? 'var(--accent)' : 'var(--green)'} ${strength}%,#202129)`,
              }}
              title={card.title + ' · ' + label + ' · #' + p.id + ' [' + shape(p, batch) + ']'}
              onMouseEnter={() => setHover(p.id)}
              onMouseLeave={() => setHover(undefined)}
              onClick={() => select(p.id)}
            >
              <span className="node-title">
                <Glyph p={p} group={group} />
                <b>{card.title}</b>
                <small>#{p.id}</small>
                <span className="node-shape">{shape(p, batch).replaceAll(' ', '')}</span>
              </span>
              <span className="node-signals">
                {mode !== 'Gradient RMS' && (
                  <span className="node-value" title={'Value RMS · ' + (s?.v ?? '—')}>
                    <i>{mode === both ? 'v' : 'Value'}</i>
                    {fmt(s?.v)}
                  </span>
                )}
                {mode !== 'Value RMS' && (
                  <span className="node-gradient" title={'Gradient RMS · ' + (s?.g ?? '—')}>
                    <i>{mode === both ? '∇' : 'Gradient'}</i>
                    {fmt(s?.g)}
                  </span>
                )}
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

type Props = {
  enabled: boolean
  graph: Graph
  run: Run
  step: number
  node: number
  select: (i: number) => void
  track: (m: Metric) => void
  view?: View
  open: () => void
}

export function Inspector({ enabled, graph, run, step, node, select, track, view, open }: Props) {
  const [group, setGroup] = useState('Tensors')
  const [mode, color] = useState(both)
  const [manual, scale] = useState<number | 'fit'>()
  const { ref, w, h } = useSize()
  const narrow = w > 0 && w < 565,
    summary = group === 'Layers'
  const map = useMemo(() => graphLayout(graph, summary, narrow), [graph, summary, narrow])
  const focus = graph.nodes[node] ?? graph.nodes[0]
  const selected = map.byId.get(focus.id)!
  const drag = useRef<number[]>([])
  const body = useRef<HTMLDivElement>(null)
  const fit = w && h ? Math.min(1.15, (w - 4) / map.width, (h - 4) / map.height) : 1
  // Preserve legibility on deep graphs. Fit graph remains available for an overview.
  const normal = Math.max(0.7, Math.min(1.05, (w - 4) / map.width, Math.max(0.85, fit)))
  const zoom = manual === 'fit' ? fit : (manual ?? normal)
  const targets = useMemo(
    () => new Set(map.cards.map(({ tensor }) => role(graph, tensor))),
    [graph, map],
  )

  function center() {
    const el = ref.current!
    el.scrollTo(
      (selected.x + cardWidth / 2) * zoom - el.clientWidth / 2,
      (selected.y + cardHeight / 2) * zoom - el.clientHeight / 2,
    )
  }
  useLayoutEffect(() => {
    const el = ref.current!
    const x = selected.x * zoom,
      y = selected.y * zoom
    if (
      x < el.scrollLeft ||
      y < el.scrollTop ||
      x + cardWidth * zoom > el.scrollLeft + el.clientWidth ||
      y + cardHeight * zoom > el.scrollTop + el.clientHeight
    )
      center()
  }, [selected, zoom, w, h])
  useLayoutEffect(() => {
    body.current!.scrollTop = 0
  }, [focus])
  function choose(id: number) {
    if (summary && map.byId.get(id)?.tensor.id !== id) changeGroup('Tensors')
    if (id === node) center()
    else select(id)
  }
  useKeys(
    {
      ArrowUp: () => choose(Math.max(0, node - 1)),
      ArrowDown: () => choose(Math.min(graph.nodes.length - 1, node + 1)),
    },
    enabled,
  )
  function changeGroup(next: string) {
    setGroup(next)
    scale(undefined)
    const output = map.layers.get(focus.id)?.members.at(-1)
    if (next === 'Layers' && output && output.id !== focus.id) select(output.id)
  }
  return (
    <div className="inspector">
      <div className="pane graph">
        <div className="graph-head">
          <h3>Network graph</h3>
          <Hint text="Read from top to bottom. Parameters enter from the left. Dashed arrows skip steps in the diagram. Switch to Layers to group each matrix product with its bias and activation. Drag empty space to pan." />
          <span className="spacer" />
          <Pick value={group} set={changeGroup} options={['Tensors', 'Layers']} label="Graph detail" />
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
        <div className="graph-legend">
          {roles
            .filter((name) => targets.has(name))
            .map((name) => (
              <span data-role={name} key={name}>
                <i />
                {name}
              </span>
            ))}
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
          <Diagram
            map={map}
            g={graph}
            batch={run.c.batch}
            mode={mode}
            zoom={zoom}
            focus={focus}
            view={view}
            select={choose}
            narrow={narrow}
            summary={summary}
          />
        </div>
        <div className="zoom">
          <button
            className="icon"
            title="Zoom out"
            onClick={() => scale(Math.max(Math.min(fit, 0.1), zoom - 0.1))}
          >
            <Minus />
          </button>
          <button title="Reset zoom" onClick={() => scale(undefined)}>
            {Math.round(100 * zoom)}%
          </button>
          <button className="icon" title="Zoom in" onClick={() => scale(Math.min(2, zoom + 0.1))}>
            <Plus />
          </button>
          <button className="icon" title="Fit graph" onClick={() => scale('fit')}>
            <Scan />
          </button>
          <button className="icon" title="Center selected tensor" onClick={center}>
            <LocateFixed />
          </button>
          <span className="spacer" />
          <div className="rms-key">
            {mode !== 'Gradient RMS' && (
              <span>
                <i>v</i> Value
              </span>
            )}
            {mode !== 'Value RMS' && (
              <span className="grad">
                <i>∇</i> Gradient
              </span>
            )}
            <Hint text="Root mean square across all tensor entries. Gradient means the derivative of the loss with respect to this tensor. Select one signal to shade cards by its RMS." />
          </div>
        </div>
      </div>
      <div className="pane tensor">
        <div className="graph-head">
          <h3>Tensor inspector</h3>
          <span className="spacer" />
          <button
            className="icon"
            title="Previous tensor (↑)"
            aria-label="Previous tensor"
            aria-keyshortcuts="ArrowUp"
            disabled={!node}
            onClick={() => choose(node - 1)}
          >
            <ChevronLeft />
          </button>
          <label className="pick tensor-jump">
            {graph.nodes.length} tensors
            <ChevronDown />
            <select
              value={focus.id}
              aria-label="Inspect tensor"
              onChange={(e) => choose(+e.target.value)}
            >
              {graph.nodes.map((p) => (
                <option key={p.id} value={p.id}>
                  #{p.id} · {tensorName(p)} [{shape(p, run.c.batch)}] · {role(graph, p)}
                  {map.layers.has(p.id) && ' · Layer ' + p.layer}
                </option>
              ))}
            </select>
          </label>
          <button
            className="icon"
            title="Next tensor (↓)"
            aria-label="Next tensor"
            aria-keyshortcuts="ArrowDown"
            disabled={node === graph.nodes.length - 1}
            onClick={() => choose(node + 1)}
          >
            <ChevronRight />
          </button>
        </div>
        <div className="tensor-body" ref={body}>
          {view?.node === focus.id && view.t !== step && <small>Evaluating step {step}…</small>}
          {view?.node === focus.id ? (
            <Details
              key={focus.id}
              node={focus}
              inLayer={map.layers.has(focus.id)}
              run={run}
              g={graph}
              view={view}
              select={choose}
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
