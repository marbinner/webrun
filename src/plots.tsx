import {
  memo,
  useId,
  useState,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  type ReactNode,
} from 'react'
import { Maximize2, Minimize2, Info, ChevronDown, Check, SlidersHorizontal } from 'lucide-react'
import { PanelControls, PanelSize, useTile } from './board'
import { type Config } from './config'
import { data } from './data'
import { type Row, type Surface } from './engine'
import { fmt } from './format'
export const purple = '#b59aff',
  mint = '#4adebf',
  amber = '#ffb569',
  pink = '#f98aad',
  blue = '#70b2ff'
export const palette = [purple, mint, amber, pink, blue, '#e1d478']
export function useSize() {
  const ref = useRef<HTMLDivElement>(null)
  const [size, set] = useState({ w: 0, h: 0 })
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([{ contentRect: r }]) =>
      set({ w: Math.floor(r.width), h: Math.floor(r.height) }),
    )
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [])
  return { ref, ...size }
}
export function Hint({ text }: { text: string }) {
  const tip = useRef<HTMLSpanElement>(null)
  const [visible, show] = useState(false)
  useLayoutEffect(() => {
    if (!visible) return
    // The top layer keeps explanations clear of scrollable charts and dialogs.
    const el = tip.current!
    const anchor = el.parentElement!.getBoundingClientRect()
    el.showPopover?.()
    const { width, height } = el.getBoundingClientRect()
    const x = anchor.left + (anchor.width - width) / 2
    const below = anchor.bottom + 7
    el.style.left = Math.max(8, Math.min(x, window.innerWidth - width - 8)) + 'px'
    el.style.top =
      (below + height + 8 <= window.innerHeight ? below : Math.max(8, anchor.top - height - 7)) + 'px'
    const dismiss = () => show(false)
    window.addEventListener('scroll', dismiss, true)
    window.addEventListener('resize', dismiss)
    return () => {
      el.hidePopover?.()
      window.removeEventListener('scroll', dismiss, true)
      window.removeEventListener('resize', dismiss)
    }
  }, [visible, text])
  return (
    <span
      className="hint"
      aria-label={text}
      tabIndex={0}
      onMouseEnter={() => show(true)}
      onMouseLeave={() => show(false)}
      onFocus={() => show(true)}
      onBlur={() => show(false)}
      onKeyDown={(e) => {
        if (visible && e.key === 'Escape') {
          e.preventDefault()
          e.stopPropagation()
          show(false)
        }
      }}
    >
      <Info size={13} />
      <span ref={tip} role="tooltip" hidden={!visible} popover="manual">
        {text}
      </span>
    </span>
  )
}
export function Panel({
  title,
  info,
  action,
  children,
  className = '',
}: {
  title: string
  info?: string
  action?: ReactNode
  children: ReactNode
  className?: string
}) {
  const tile = useTile()
  const [big, setBig] = useState(false)
  useEffect(() => {
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('dialog[open],.popover')) setBig(false)
    }
    if (big) window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
  }, [big])
  return (
    <div className={'panel ' + className + (big ? ' enlarged' : '')}>
      <div className="panel-top">
        {!big && <PanelControls title={title} />}
        <h3
          title={title}
          onDoubleClick={() => {
            if (!big) tile?.toggle()
          }}
        >
          {title}
        </h3>
        {info && !tile?.closed && <Hint text={info} />}
        <div className="spacer" />
        {!tile?.closed && action}
        {!big && tile && <PanelSize title={title} />}
        <button
          className="icon"
          title={big ? 'Restore' : 'Expand ' + title}
          onClick={() => {
            if (tile?.closed) tile.toggle()
            else setBig(!big)
          }}
        >
          {big ? <Minimize2 /> : <Maximize2 />}
        </button>
      </div>
      {children}
    </div>
  )
}
export function Legend({ color, children }: { color: string; children: ReactNode }) {
  return (
    <span className="legend">
      <i style={{ background: color }} />
      {children}
    </span>
  )
}
export const Mini = memo(function Mini({ name }: { name: string }) {
  const points = data({ dataset: name, size: 70, dataSeed: 17, noise: 0.09 })
  return (
    <svg viewBox="-2 -2 4 4" aria-hidden="true">
      {points.map(([x, y, c], i) => (
        <circle key={i} cx={x} cy={-y} r={0.093} fill={c ? mint : purple} />
      ))}
    </svg>
  )
})
function sample(a: Float32Array, n: number, x: number, y: number) {
  const u = Math.min(n - 1.00001, x * (n - 1)),
    v = Math.min(n - 1.00001, y * (n - 1)),
    i = Math.floor(u),
    j = Math.floor(v),
    k = j * n + i
  return (
    (1 - v + j) * ((1 - u + i) * a[k] + (u - i) * a[k + 1]) +
    (v - j) * ((1 - u + i) * a[k + n] + (u - i) * a[k + n + 1])
  )
}
export function Boundary({
  c,
  view,
  acc,
  onVisibility,
}: {
  c: Config
  view?: Surface
  acc?: number
  onVisibility: (visible: boolean) => void
}) {
  const { ref, w, h } = useSize(),
    cv = useRef<HTMLCanvasElement>(null)
  const [display, set] = useState('Training')
  const [hover, tip] = useState<number>()
  const points = useMemo(() => data(c, display === 'Validation'), [c, display])
  const closed = useTile()?.closed
  useEffect(() => onVisibility(!closed), [closed, onVisibility])
  const a = view?.surface,
    n = view?.side || 0
  useLayoutEffect(() => {
    if (closed || !cv.current || !w || !h) return
    const canvas = cv.current,
      ctx = canvas.getContext('2d')!,
      ratio = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = w * ratio
    canvas.height = h * ratio
    ctx.scale(ratio, ratio)
    if (a) {
      const img = ctx.createImageData(w, h)
      for (let py = 0; py < h; py++)
        for (let px = 0; px < w; px++) {
          const p = sample(a, n, px / w, py / h),
            d = Math.pow(Math.abs(2 * p - 1), 0.45),
            k = 4 * (py * w + px)
          img.data[k] = 26 + (p > 0.5 ? 0 : 58) * d
          img.data[k + 1] = 29 + (p > 0.5 ? 77 : 33) * d
          img.data[k + 2] = 40 + (p > 0.5 ? 66 : 107) * d
          img.data[k + 3] = 255
        }
      const off = document.createElement('canvas')
      off.width = w
      off.height = h
      off.getContext('2d')!.putImageData(img, 0, 0)
      ctx.drawImage(off, 0, 0)
      // Marching squares on a logit scale emphasizes level sets in confident regions.
      const s = new Float64Array(5)
      for (const threshold of [-8, -5, -3, -1.5, 0, 1.5, 3, 5, 8]) {
        const level = 1 / (1 + Math.exp(-threshold))
        ctx.beginPath()
        for (let y = 0; y < n - 1; y++)
          for (let x = 0; x < n - 1; x++) {
            const k = y * n + x
            s[0] = s[4] = a[k]
            s[1] = a[k + 1]
            s[2] = a[k + n + 1]
            s[3] = a[k + n]
            if (
              s[0] < level === s[1] < level &&
              s[0] < level === s[2] < level &&
              s[0] < level === s[3] < level
            )
              continue
            let move = true
            for (let j = 0; j < 4; j++) {
              if (s[j] < level === s[j + 1] < level) continue
              const t = (level - s[j]) / (s[j + 1] - s[j])
              const xx = x + (j === 0 ? t : j === 1 ? 1 : j === 2 ? 1 - t : 0),
                yy = y + (j === 0 ? 0 : j === 1 ? t : j === 2 ? 1 : 1 - t)
              ctx[move ? 'moveTo' : 'lineTo']((xx * w) / (n - 1), (yy * h) / (n - 1))
              move = !move
            }
          }
        ctx.lineWidth = threshold === 0 ? 1.7 : 1
        ctx.strokeStyle = threshold === 0 ? '#d4daf9dd' : threshold > 0 ? '#6cead446' : '#b39cfc55'
        ctx.stroke()
      }
    }
    ctx.strokeStyle = '#d3dbff17'
    ctx.lineWidth = 1
    for (let i = -2; i <= 2; i++) {
      const x = (0.5 + i / 4.4) * w,
        y = (0.5 + i / 4.4) * h
      ctx.beginPath()
      ctx.moveTo(x, 0)
      ctx.lineTo(x, h)
      ctx.moveTo(0, y)
      ctx.lineTo(w, y)
      ctx.stroke()
    }
    if (display !== 'Surface')
      for (const [x, y, l] of points) {
        ctx.beginPath()
        ctx.arc(
          w * (x / 4.4 + 0.5),
          h * (0.5 - y / 4.4),
          Math.max(1.6, Math.min(4.5, w / 128, h / 65)) * Math.min(1, Math.sqrt(720 / c.size)),
          0,
          Math.PI * 2,
        )
        ctx.fillStyle = l ? '#66f5d5' : '#c6afff'
        ctx.strokeStyle = l ? '#103d3b' : '#2c214e'
        ctx.lineWidth = 1.1
        ctx.fill()
        ctx.stroke()
      }
  }, [a, n, w, h, display, points, c.size, closed])
  return (
    <Panel
      title="Decision boundary"
      info="The display is recomputed in WASM at the nearest saved state or replayed step. Color shows the model’s predicted class. The central contour is P(class 1) = 0.5. Hover to inspect probabilities."
      action={
        <Pick
          value={display}
          options={['Training', 'Validation', 'Surface']}
          set={set}
          label="Examples"
        />
      }
    >
      <div
        className="field"
        ref={ref}
        onMouseLeave={() => tip(undefined)}
        onMouseMove={(e) => {
          if (a) {
            const r = e.currentTarget.getBoundingClientRect()
            tip(
              sample(a, n, Math.max(0, (e.clientX - r.left) / w), Math.max(0, (e.clientY - r.top) / h)),
            )
          }
        }}
      >
        <canvas ref={cv} aria-label="Network decision surface and class labels" />
        {!a && <b className="loading">Computing surface…</b>}
      </div>
      <div className="fieldkey">
        <Legend color={purple}>Class 0</Legend>
        <Legend color={mint}>Class 1</Legend>
        <span className="spacer" />
        <span>
          {hover == null ? 'Validation accuracy' : 'P(class 1)'}{' '}
          <b>
            {hover != null
              ? (hover * 100).toFixed(1) + '%'
              : acc == null
                ? '—'
                : (acc * 100).toFixed(1) + '%'}
          </b>
        </span>
      </div>
    </Panel>
  )
}
export function Pick({
  value,
  options,
  set,
  label,
}: {
  value: string
  options: readonly string[]
  set: (x: string) => void
  label: string
}) {
  return (
    <label className="pick">
      {value}
      <ChevronDown size={13} />
      <select aria-label={label} value={value} onChange={(e) => set(e.target.value)}>
        {options.map((x) => (
          <option key={x}>{x}</option>
        ))}
      </select>
    </label>
  )
}
export type Series = { name: string; color: string; ys: (number | undefined)[]; dash?: boolean }
function ticks(low: number, high: number, count: number) {
  const raw = (high - low) / count,
    unit = 10 ** Math.floor(Math.log10(raw)),
    step = ([1, 2, 2.5, 5, 10].find((x) => x >= raw / unit) ?? 10) * unit
  const min = Math.floor(low / step) * step,
    max = Math.ceil(high / step) * step
  return {
    min,
    max,
    values: Array.from({ length: Math.round((max - min) / step) + 1 }, (_, i) => min + i * step),
  }
}
// Sparse validation and probe curves show the nearest observation at or before
// the focused step. Keep the entire trace, including single-step extrema.
function latestPoint(points: number[][], focus: number) {
  let lo = 0,
    hi = points.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (points[mid][0] <= focus) lo = mid + 1
    else hi = mid
  }
  return lo ? points[lo - 1][0] : -1
}

function plotGeometry(
  series: Series[],
  log: boolean,
  steps: number,
  w: number,
  h: number,
  fitY: boolean,
) {
  const transform = (value: number) => (log ? Math.log10(value) : value)
  let max = -Infinity,
    min = Infinity
  const lines = series.map((s) => {
    const points: number[][] = []
    const samples: number[][] = []
    const singular: number[] = []
    s.ys.forEach((v, i) => {
      if (v == null) return
      // Infinity represents a singular matrix. NaN records an undefined
      // diagnostic (e.g. the zero matrix). Neither belongs on a finite axis.
      if (!Number.isFinite(v)) {
        samples.push([i, v])
        if (v === Infinity) singular.push(i)
        return
      }
      if (log && v <= 0) return
      const y = transform(v)
      max = Math.max(max, y)
      min = Math.min(min, y)
      const point = [i, y]
      points.push(point)
      samples.push(point)
    })
    return { ...s, points, samples, singular }
  })
  const empty = max === -Infinity
  if (empty) {
    max = 1
    min = 0
  }
  if (!fitY && !log && min > 0) min = 0
  if (min === max) {
    const margin = Math.max(1, Math.abs(max) * 0.1)
    max += margin
    min -= margin
  }
  const yr = ticks(min, max, h > 260 ? 7 : h > 135 ? 5 : 3)
  const left = Math.max(41, ...yr.values.map((v) => 11 + 6 * fmt(log ? 10 ** v : v, 3).length)),
    right = w - 12,
    top = 10,
    bottom = h - 23
  const x = (i: number) => left + ((right - left) * i) / steps,
    y = (v: number) => bottom - ((bottom - top) * (v - yr.min)) / (yr.max - yr.min)
  const xTicks = Array.from({ length: w < 380 ? 5 : 7 }, (_, i) =>
    Math.round((i * steps) / (w < 380 ? 4 : 6)),
  )
  const round = (v: number) => v.toFixed(2)
  const paths = lines.map((line) => {
    const d = line.samples
      .map(([i, v], k) =>
        Number.isFinite(v)
          ? `${k && Number.isFinite(line.samples[k - 1][1]) ? 'L' : 'M'}${round(x(i))} ${round(y(v))}`
          : '',
      )
      .join('')
    return { ...line, d }
  })
  return { empty, yr, left, right, top, bottom, x, y, xTicks, paths }
}

export function Plot({
  title,
  info,
  series,
  t,
  select,
  steps,
  hover,
  onHover,
  action,
  annotation,
  xAxis,
  initialLog = false,
  fitY = false,
  emptyLabel,
}: {
  title: string
  info: string
  series: Series[]
  t: number
  select: (x: number) => void
  steps: number
  hover?: number
  onHover: (x?: number) => void
  action?: ReactNode
  annotation?: ReactNode
  xAxis?: { label: string; value: (i: number) => number; ticks: number[] }
  initialLog?: boolean
  fitY?: boolean
  emptyLabel?: string
}) {
  const { ref, w, h } = useSize()
  const [scale, set] = useState(initialLog ? 'Log' : 'Linear')
  const log = scale === 'Log',
    focus = hover ?? t
  const transform = (y: number) => (log ? Math.log10(y) : y)
  const closed = useTile()?.closed
  const { empty, yr, left, right, top, bottom, x, y, xTicks, paths } = useMemo(
    () => plotGeometry(closed ? [] : series, log, steps, w, h, fitY),
    [series, log, steps, w, h, closed, fitY],
  )
  const lines = paths.map((line) => {
    const at = latestPoint(line.samples, focus)
    return { ...line, at, latest: line.ys[at] }
  })
  const id = useId()
  function fromEvent(e: React.PointerEvent) {
    return Math.min(
      steps,
      Math.max(
        0,
        Math.round(
          (steps * (e.clientX - e.currentTarget.getBoundingClientRect().left - left)) / (right - left),
        ),
      ),
    )
  }
  return (
    <Panel
      title={title}
      info={info}
      action={
        <>
          {action}
          {xAxis ? (
            <span className="subtle mono">
              {xAxis.label} = {fmt(xAxis.value(focus), 2)}
            </span>
          ) : (
            <Pick value={scale} options={['Linear', 'Log']} set={set} label={title + ' scale'} />
          )}
        </>
      }
    >
      <div className="readings">
        {lines.map((s, i) => (
          <Legend key={i} color={s.color}>
            {s.name}
            <strong>
              {s.latest === Infinity
                ? '∞'
                : s.latest == null || !Number.isFinite(s.latest)
                  ? '—'
                  : Math.abs(s.latest) < 0.001 || Math.abs(s.latest) >= 10000
                    ? fmt(s.latest, 4)
                    : Number(s.latest).toFixed(4)}
            </strong>
            {s.latest !== undefined && s.at !== focus && <small>at {s.at}</small>}
          </Legend>
        ))}
        {annotation}
      </div>
      <div
        ref={ref}
        className="plot"
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId)
          select(fromEvent(e))
        }}
        onPointerMove={(e) => {
          const i = fromEvent(e)
          onHover(i)
          if (e.buttons === 1) select(i)
        }}
        onPointerLeave={() => onHover()}
      >
        {w > 0 && h > 30 && series.length > 0 && (
          <svg width={w} height={h} aria-label={title + ' over ' + (xAxis?.label ?? 'training steps')}>
            <defs>
              <linearGradient x1="0" x2="0" y1="0" y2="1" id={id}>
                <stop offset="0%" stopColor={series[0].color} stopOpacity=".18" />
                <stop offset="100%" stopColor={series[0].color} stopOpacity=".015" />
              </linearGradient>
            </defs>
            {yr.values.map((v, i) => (
              <g key={i}>
                <path d={`M${left} ${y(v)}H${right}`} stroke="var(--grid)" strokeDasharray="3 4" />
                <text textAnchor="end" x={left - 9} y={y(v) + 3}>
                  {fmt(log ? 10 ** v : v, 3)}
                </text>
              </g>
            ))}
            {[...new Set(xAxis?.ticks ?? xTicks)].map((i) => (
              <g key={i}>
                <path d={`M${x(i)} ${top}V${bottom}`} stroke="var(--grid)" opacity={0.55} />
                <text x={x(i)} y={h - 4} textAnchor="middle">
                  {xAxis ? fmt(xAxis.value(i), 2) : i}
                </text>
              </g>
            ))}
            {lines.map(({ singular, color }, j) => (
              <g key={j} fill={color}>
                {singular.map((i) => (
                  <path key={i} d={`M${x(i)} ${top}l-3 5h6Z`}>
                    <title>Step {i} · Singular matrix</title>
                  </path>
                ))}
              </g>
            ))}
            {lines.map(({ points, samples, color, dash, d }, j) => {
              if (!points.length) return null
              return (
                <g key={j}>
                  {!j && !xAxis && samples.length === points.length && (
                    <path d={d + `V${bottom}H${x(points[0][0])}Z`} fill={`url(#${id})`} />
                  )}
                  <path
                    d={d}
                    stroke={color}
                    strokeWidth={j ? 1.65 : 1.9}
                    strokeDasharray={dash ? '5 4' : undefined}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    fill="none"
                  />
                  {(points.length < 35 || samples.length !== points.length) &&
                    points.map(([i, v]) => <circle key={i} cx={x(i)} cy={y(v)} r="2.4" fill={color} />)}
                </g>
              )
            })}
            {!empty && (focus < steps || hover != null) && (
              <line
                x1={x(focus)}
                x2={x(focus)}
                y1={top}
                y2={bottom}
                stroke="#e5e6fa88"
                strokeDasharray="3 3"
              />
            )}
            {lines.map(
              ({ at, latest, color }, i) =>
                latest !== undefined &&
                Number.isFinite(latest) && (
                  <circle
                    key={i}
                    cx={x(at)}
                    cy={y(transform(latest))}
                    r="3.6"
                    fill={color}
                    stroke="#191b22"
                    strokeWidth="1.5"
                  />
                ),
            )}
          </svg>
        )}
        {hover != null && !xAxis && (
          <span className="hoverstep" style={{ left: Math.min(w - 72, x(hover) + 6) }}>
            Step {hover}
          </span>
        )}
        {empty && (
          <span className="loading">
            {emptyLabel ??
              (lines.some((s) => s.singular.length)
                ? 'Rank deficient · κ = ∞'
                : lines.some((s) => s.samples.length)
                  ? 'Undefined'
                  : 'No samples')}
          </span>
        )}
      </div>
    </Panel>
  )
}
export function getSeries(
  rows: Row[],
  key: 'loss' | 'val' | 'grad' | 'lambda' | 'weight' | 'acc' | 'stalled' | number,
  name: string,
  color: string,
  dash = false,
): Series {
  const ys: (number | undefined)[] = []
  for (const r of rows) ys[r.t] = typeof key === 'number' ? r.layers[key] : r[key]
  return { name, ys, color, dash }
}
export function Options({
  label,
  options,
  value,
  select,
}: {
  label: string
  options: string[]
  value: string
  select: (s: string) => void
}) {
  const [open, set] = useState(false)
  useEffect(() => {
    if (!open) return
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') set(false)
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [open])
  return (
    <div className="popover-anchor">
      <button title={label} className="icon" onClick={() => set(!open)}>
        <SlidersHorizontal />
      </button>
      {open && (
        <>
          <div className="shield" onClick={() => set(false)} />
          <div className="popover">
            {options.map((x) => (
              <button
                key={x}
                onClick={() => {
                  select(x)
                  set(false)
                }}
              >
                {x}
                {value === x && <Check size="15" />}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
