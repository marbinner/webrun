import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ChartNoAxesCombined,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Download,
  Pin,
  PinOff,
} from 'lucide-react'
import { Op, isBatched } from './abi'
import { type Metric } from './app/useTrace'
import { type View, type Floats } from './engine'
import { download } from './export'
import { fmt } from './format'
import { type Graph, type Tensor } from './graph'
import { operation, role, tensorName } from './graphLayout'
import { symbolFor, spectrum } from './observables'
import { Pick } from './plots'
import { type Run } from './run'
import { Connections, Glyph, shape } from './tensorIdentity'

// Preserve the significant digits of small gradients in the narrow readout.
function entry(x: number) {
  if (!Number.isFinite(x)) return String(x)
  return x !== 0 && (Math.abs(x) < 1e-4 || Math.abs(x) >= 1e5)
    ? x.toExponential(5)
    : String(+x.toPrecision(8))
}
function Heat({
  signal,
  values,
  max,
  cols,
  pick,
  idx,
}: {
  signal: string
  values: Floats
  max: number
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
    const img = ctx.createImageData(w, h)
    const positive = [81, 227, 194],
      negative = [185, 145, 255]
    const scale = max || 1
    let i = 0
    for (let y = 0; y < h; y++) {
      const offset = Math.floor((y * rows) / h) * cols
      for (let x = 0; x < w; x++) {
        const v = values[offset + Math.floor((x * cols) / w)]
        const a = Math.sqrt(Math.abs(v) / scale)
        const rgb = v > 0 ? positive : negative
        for (let j = 0; j < 3; j++) img.data[i++] = 28 + (rgb[j] - 28) * a
        img.data[i++] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [values, cols, rows, max])
  return (
    <>
      <div className="tensorfield">
        <canvas
          aria-label={signal + ' heatmap'}
          title={signal + ' · purple is negative, green is positive · scale ±' + entry(max)}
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
      <div
        className="signal-scale"
        title="Each map uses its own range. Brightness scales with the square root of the magnitude."
      >
        <span>{fmt(-max, 3)}</span>
        <i />
        {fmt(max, 3)}
      </div>
    </>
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
  return {
    Mean: mean,
    'Std dev': Math.sqrt(Math.max(0, squares / a.length - mean * mean)),
    RMS: Math.sqrt(squares / a.length),
    'L2 norm': Math.sqrt(squares),
    Min: min,
    Max: max,
    Zeros: (100 * zeros) / a.length,
  }
}
function Histogram({ arr, min, max }: { arr: Floats; min: number; max: number }) {
  const [open, toggle] = useState(false)
  const hist = useMemo(() => {
    if (!open) return
    const buckets = Array<number>(32).fill(0)
    const span = max - min
    for (const v of arr) {
      if (Number.isFinite(v))
        buckets[span === 0 ? 16 : Math.min(31, Math.floor((32 * (v - min)) / span))]++
    }
    return buckets
  }, [arr, min, max, open])
  const peak = hist ? Math.max(1, ...hist) : 1
  return (
    <details className="hist" onToggle={(e) => toggle(e.currentTarget.open)}>
      <summary>Distribution · {arr.length.toLocaleString()} entries</summary>
      <div>
        {hist?.map((n, i) => (
          <i key={i} style={{ height: (100 * n) / peak + '%' }} title={n + ' entries'} />
        ))}
      </div>
      <span>
        <small>{fmt(min)}</small>
        <small>{fmt(max)}</small>
      </span>
    </details>
  )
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
export function Details({
  node,
  inLayer,
  run,
  view,
  g,
  select,
  track,
}: {
  node: Tensor
  inLayer: boolean
  run: Run
  view: View
  g: Graph
  select: (i: number) => void
  track: (m: Metric) => void
}) {
  const [mode, set] = useState('Value'),
    [paired, setPaired] = useState(true),
    [index, pick] = useState(0),
    [pinned, pin] = useState<{ t: number; data: Floats }>(),
    [table, setTable] = useState(false)
  const [exporting, setExporting] = useState(false)
  const data = useMemo(() => {
    const signals: Record<string, Floats> = { Value: view.v, Gradient: view.g }
    if (view.master) signals['Master weight'] = view.master
    if (view.m && ['SGD', 'AdamW', 'Custom'].includes(run.c.optimizer)) signals['Momentum'] = view.m
    if (view.s && ['AdamW', 'RMSProp', 'AdaGrad'].includes(run.c.optimizer))
      signals['Second moment'] = view.s
    for (const edge of view.edges) signals['Via #' + edge.id + ' · ' + (edge.side + 1)] = edge.value
    return signals
  }, [view, run.c.optimizer])
  const canPair = mode === 'Value' || mode === 'Gradient'
  const pair = canPair && paired && !table
  // Switching the active signal in a pair only changes which summary is shown.
  const single = pair ? undefined : mode
  const readings = useMemo(
    () =>
      (single ? [single] : ['Value', 'Gradient']).map((signal) => {
        const values = data[signal] ?? data.Value
        return { signal, values, summary: stats(values) }
      }),
    [data, single],
  )
  const { values: arr, summary: desc } = readings.find((r) => r.signal === mode)!
  const rawSeries = mode === 'Value' ? view.g : arr
  function choose(signal: string) {
    if (signal !== mode) {
      set(signal)
      pin(undefined)
    }
  }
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
  const cols = node.cols,
    idx = Math.max(0, Math.min(arr.length - 1, index)),
    example = Math.floor(idx / (cols * node.rows))
  const row = Math.floor(idx / cols),
    col = idx % cols
  const saved = useMemo(() => {
    const row = run.rows[view.t]
    return row?.t === view.t ? row.loss : run.rows.findLast((r) => r.t === view.t)?.loss
  }, [run.rows, view.t])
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
      <div className="tensor-title" data-role={role(g, node)}>
        <Glyph p={node} />
        <h2>{tensorName(node)}</h2>
        <small>#{node.id}</small>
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
      <div className="tensor-kind" data-role={role(g, node)}>
        <b>{role(g, node)}</b> · {operation(g, node)}
        {inLayer && ' · Layer ' + node.layer}
      </div>
      <p className="dim mono">
        [{shape(node, run.c.batch)}] · {arr instanceof Float64Array ? 'FP64' : 'FP32'} · step {view.t}
      </p>
      <Connections g={g} node={node} select={select} />
      <div className="tensor-toolbar">
        <Pick label="Tensor signal" options={Object.keys(data)} value={mode} set={choose} />
        <button
          className="icon"
          title={pinned ? 'Unpin reference' : 'Pin tensor at this step'}
          onClick={() => pin(pinned ? undefined : { t: view.t, data: arr.slice() })}
        >
          {pinned ? <PinOff /> : <Pin />}
        </button>
        <span className="spacer" />
        {canPair && !table && (
          <button
            className="icon"
            title={paired ? 'Show only ' + mode.toLowerCase() : 'Show value and gradient'}
            aria-pressed={paired}
            onClick={() => setPaired(!paired)}
          >
            <Columns2 />
          </button>
        )}
        <button className="link" onClick={() => setTable(!table)}>
          {table ? 'Heatmap' : 'Raw values'}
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
                <td title={String(view.v[idx + i])}>{entry(view.v[idx + i])}</td>
                <td title={String(rawSeries[idx + i])}>{entry(rawSeries[idx + i])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <div className={pair ? 'signal-pair' : undefined}>
          {readings.map(({ signal, values, summary }) => (
            <div key={signal}>
              <Heat
                signal={signal}
                values={values}
                max={Math.max(-summary.Min, summary.Max)}
                cols={cols}
                idx={idx}
                pick={(i) => {
                  choose(signal)
                  pick(i)
                }}
              />
              {pair && (
                <button
                  className="signal-reading"
                  aria-pressed={mode === signal}
                  title={signal + ' [' + idx + '] = ' + values[idx]}
                  onClick={() => choose(signal)}
                >
                  {signal}
                  <b className="mono">{entry(values[idx])}</b>
                </button>
              )}
            </div>
          ))}
        </div>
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
        {pair ? (
          <small>
            Row {row} · column {col}
          </small>
        ) : (
          <b className="mono" title={String(arr[idx])}>
            {entry(arr[idx])}
          </b>
        )}
      </div>
      {(!pair || isBatched(node.op)) && (
        <p className="dim">
          {!pair && (
            <>
              Row {row} · column {col}
            </>
          )}
          {isBatched(node.op) && (pair ? '' : ' · ') + line + ' example #' + view.ids[example]}
        </p>
      )}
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
      <h3 className="stats-title">{mode} statistics</h3>
      <Histogram arr={arr} min={desc.Min} max={desc.Max} />
      {node.cols > 1 && arr.length / node.cols > 1 && <Spectrum a={arr} cols={node.cols} />}
      <div className="stats">
        {Object.entries(desc).map(([label, value]) => (
          <div key={label}>
            <small>{label}</small>
            <b>
              {fmt(value, 5)}
              {label === 'Zeros' ? '%' : ''}
            </b>
          </div>
        ))}
      </div>
      {node.op === Op.MM && (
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
      <div className="source">
        {source} ·{' '}
        {isGPU || view.from !== view.t ? 'loss drift ' + drift.toExponential(2) : 'WASM evaluation'}
      </div>
    </>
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
