import { Board } from './board'
import { lrAt } from './config'
import { ContinueTraining } from './continue'
import { configAt, extendRun, combineProfile } from './run'
import { saveCheckpoint, readCheckpoint } from './storage'
import { Sigma, StepForward } from 'lucide-react'
import { Suspense, lazy } from 'react'
const RunSetup = lazy(() => import('./setup'))
const Dock = lazy(async () => ({ default: (await import('./setup')).Dock }))
import { Metrics, MetricEditor, type Metric, useTrace } from './metrics'
import { Performance } from './performance'
import { ChartNoAxesCombined, Gauge } from 'lucide-react'
import { useState, useRef, useEffect, useMemo } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  Network,
  Grid2x2,
  Grid3x3,
  History,
  Download,
  ChevronDown,
  Check,
  GitFork,
  GitCompare,
  Share2,
  Play,
  Pause,
  SkipBack,
  SkipForward,
  ChevronLeft,
  ChevronRight,
  X,
  Menu,
  Settings2,
  CircleAlert,
  Trash2,
} from 'lucide-react'
import { type Config, base, checked, compact, fmt, expand, pilot } from './config'
import { compile } from './graph'
import { type Run, makeRun, runName, status, elapsed, csv, worker } from './run'
import { type State, type View } from './engine'
import { Controls, Advanced, Fork, Modal, Primary, validate, download } from './controls'
import { Plot, Boundary, getSeries, amber, mint, purple, palette, Pick, Options } from './plots'
import { Inspector } from './inspector'
import { Sweeps } from './sweeps'
import './style.css'
import { saved, restore, persist } from './storage'

function initial() {
  const hash = location.hash.slice(1)
  if (hash)
    try {
      const c = checked(JSON.parse(decodeURIComponent(hash)))
      validate(c)
      return c
    } catch {}
  return base
}
const first = initial()
const tabs = ['Playground', 'Sweeps', 'Graph', 'Metrics', 'Performance', 'History']
const names: Record<string, string> = {
  Moons: 'Two moons',
  Circles: 'Concentric circles',
  Spirals: 'Two spirals',
  XOR: 'XOR',
  Teacher: 'Teacher–student',
}
const last = (r: Run) => r.rows.at(-1)?.t ?? 0
function Dashboard({
  run: r,
  other,
  t,
  select,
  view,
}: {
  run: Run
  other?: Run
  t: number
  select: (i: number) => void
  view?: View
}) {
  const [hover, onHover] = useState<number>(),
    [gradient, setGrad] = useState('Global'),
    [loss, setLoss] = useState('Loss'),
    [curvature, setCurve] = useState('Hessian')
  const c = r.c,
    rows = r.rows
  const props = {
    steps: Math.max(1, r.cancelled ? last(r) : c.steps, other?.c.steps ?? 0),
    t,
    select,
    hover,
    onHover,
  }
  let valid = rows.findLast((l) => l.t <= t && l.acc != null),
    probe = rows.findLast((l) => l.t <= t && l.lambda != null)
  const layers = rows[0]?.layers.length ?? 0
  const idx = Number(gradient.split(' ')[1]) - 1
  const gkey = Number.isInteger(idx) && idx < layers ? idx : 'grad'
  const lkey =
    loss === 'Accuracy'
      ? 'acc'
      : loss === 'Weight norm'
        ? 'weight'
        : loss === 'Stalled updates'
          ? 'stalled'
          : 'loss'
  const compare = (
    k: 'loss' | 'grad' | 'lambda' | 'weight' | 'stalled' | 'acc' | number,
    color: string,
  ) => (other ? [getSeries(other.rows, k, runName(other.id), color, true)] : [])
  const grads =
    gradient === 'By layer' && !other
      ? Array.from({ length: layers }, (_, i) =>
          getSeries(rows, i, 'L' + (i + 1), palette[i % palette.length]),
        )
      : [
          getSeries(rows, gkey, other ? runName(r.id) : gkey === 'grad' ? 'Global' : gradient, mint),
          ...compare(gkey, purple),
        ]
  const showRef =
    c.optimizer === 'SGD' && !c.momentum && c.batch === c.size && c.schedule === 'Constant' && !c.decay
  const curve = [
    getSeries(rows, 'lambda', other ? runName(r.id) : 'λmax', amber),
    ...compare('lambda', purple),
  ]
  if (showRef && curvature === 'With 2/η')
    curve.push({ name: '2/η', color: mint, ys: rows.map(() => 2 / c.lr), dash: true })
  type Signal = (row: Run['rows'][number], run: Run) => number | undefined
  function standard(
    id: string,
    title: string,
    label: string,
    info: string,
    read: Signal,
    color: string,
  ) {
    const line = (q: Run) => ({
      name: other ? runName(q.id) : label,
      ys: q.rows.map((m) => read(m, q)),
      color: q === r ? color : color === purple ? mint : purple,
      dash: q !== r,
    })
    return {
      id,
      content: (
        <Plot {...props} title={title} info={info} series={[line(r), ...(other ? [line(other)] : [])]} />
      ),
    }
  }
  return (
    <Board
      name="dashboard"
      items={[
        { id: 'boundary', content: <Boundary c={c} acc={valid?.acc} view={view} /> },
        {
          id: 'objective',
          content: (
            <Plot
              {...props}
              title={loss}
              info={
                loss === 'Loss'
                  ? 'Mean objective on each training batch and the held-out validation set. Select any step on the chart to inspect it.'
                  : loss === 'Stalled updates'
                    ? 'Fraction of nonzero updates lost when storing weights.'
                    : 'Values at the selected step.'
              }
              action={
                <Options
                  label="Chart metric"
                  options={['Loss', 'Accuracy', 'Weight norm', 'Stalled updates']}
                  value={loss}
                  select={setLoss}
                />
              }
              series={[
                getSeries(
                  rows,
                  lkey,
                  other
                    ? runName(r.id)
                    : lkey === 'loss'
                      ? 'Train'
                      : lkey === 'acc'
                        ? 'Validation'
                        : loss,
                  purple,
                ),
                ...(other
                  ? compare(lkey, mint)
                  : lkey === 'loss'
                    ? [getSeries(rows, 'val', 'Validation', mint)]
                    : []),
              ]}
            />
          ),
        },
        {
          id: 'gradients',
          content: (
            <Plot
              {...props}
              key={'grad' + r.id}
              title="Gradient norm"
              info="L2 norm of raw parameter gradients before the update. Each layer includes its weights and bias."
              action={
                <Pick
                  label="Gradient grouping"
                  value={other && gradient === 'By layer' ? 'Global' : gradient}
                  set={setGrad}
                  options={[
                    'Global',
                    ...(layers <= 8 && !other ? ['By layer'] : []),
                    ...Array.from({ length: layers }, (_, i) => 'Layer ' + (i + 1)),
                  ]}
                />
              }
              series={grads}
            />
          ),
        },
        {
          id: 'hessian',
          content: (
            <Plot
              {...props}
              title="Hessian eigenvalue"
              action={
                showRef ? (
                  <Pick
                    label="Stability reference"
                    options={['Hessian', 'With 2/η']}
                    value={curvature}
                    set={setCurve}
                  />
                ) : (
                  <span className="subtle">
                    {!c.probe
                      ? 'Off'
                      : !probe
                        ? 'Lanczos'
                        : !Number.isFinite(probe.lambda) || !Number.isFinite(probe.residual)
                          ? 'Probe failed'
                          : (probe.residual ?? Infinity) > 1e-4 * Math.max(1e-6, Math.abs(probe.lambda!))
                            ? 'Estimate'
                            : 'Converged'}
                  </span>
                )
              }
              info={
                c.probe
                  ? `Largest algebraic eigenvalue estimate · ${c.probeSize || c.size} training examples every ${c.probe} steps. Smooth loss in ${c.probeFormat === 'Same' ? (c.precision === 'FP64' ? 'FP64' : 'FP32') : c.probeFormat}. Probe backend ${probe?.probePath ?? 'pending'}. Latest Lanczos residual ${fmt(probe?.residual, 6)} after ${probe?.iters ?? '—'} iterations. Values between probes are connected for readability.`
                  : 'Enable curvature probes in Advanced settings.'
              }
              series={curve}
            />
          ),
        },
        standard(
          'accuracy',
          'Validation accuracy',
          'Correct (%)',
          'Percentage of held-out examples classified correctly with a zero logit threshold.',
          (m) => (m.acc == null ? undefined : 100 * m.acc),
          mint,
        ),
        standard(
          'weight',
          'Parameter norm',
          '‖θ‖₂',
          'L2 norm of all stored weights and biases, including any rounding.',
          (m) => m.weight,
          purple,
        ),
        standard(
          'rate',
          'Learning rate',
          'η',
          'The rate used for the update starting at this step. The last point is the last applied rate.',
          (m, q) =>
            m.t < (q.cancelled ? last(q) : q.c.steps) ? lrAt(configAt(q, m.t), m.t) : undefined,
          palette[4],
        ),
        standard(
          'ratio',
          'Relative gradient',
          '‖g‖₂ / ‖θ‖₂',
          'Global raw gradient norm divided by the parameter norm. Zero denominators are skipped.',
          (m) => (m.weight ? m.grad / m.weight : undefined),
          mint,
        ),
        standard(
          'stalled',
          'Stalled updates',
          'Unchanged (%)',
          'Share of nonzero changes that did not change the stored parameter on the preceding update. Master weights may still move.',
          (m) => (m.t ? 100 * m.stalled : undefined),
          amber,
        ),
        standard(
          'residual',
          'Lanczos residual',
          'Residual',
          'Residual norm of the leading Ritz pair. A smaller value indicates a better resolved eigenpair. Enable curvature in Recording to measure it.',
          (m) => m.residual,
          palette[3],
        ),
      ]}
    />
  )
}
function Timeline({
  t,
  max,
  select,
  playing,
  toggle,
}: {
  t: number
  max: number
  select: (i: number) => void
  playing: boolean
  toggle: () => void
}) {
  const [speed, setSpeed] = useState('1×')
  useEffect(() => {
    if (!playing) return
    const iv = setInterval(
      () => {
        if (t >= max) toggle()
        else select(Math.min(max, t + Math.max(1, Math.ceil(max / 300))))
      },
      60 / parseFloat(speed),
    )
    return () => clearInterval(iv)
  }, [playing, t, speed, max])
  return (
    <div className="timeline">
      <button className="icon" title="First step" onClick={() => select(0)}>
        <SkipBack />
      </button>
      <button className="icon" title="Previous step" onClick={() => select(t - 1)}>
        <ChevronLeft />
      </button>
      <button
        title={playing ? 'Pause replay' : 'Play trajectory'}
        className="replay"
        onClick={() => {
          if (!playing && t >= max) select(0)
          toggle()
        }}
      >
        {playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
      </button>
      <button className="icon" title="Next step" onClick={() => select(t + 1)}>
        <ChevronRight />
      </button>
      <button className="icon" title="Latest step" onClick={() => select(max)}>
        <SkipForward />
      </button>
      <div className="step-label">
        Step <b>{t}</b> / {max}
      </div>
      <input
        aria-label="Training step"
        type="range"
        min="0"
        max={max || 1}
        value={t}
        style={{
          background: `linear-gradient(to right,var(--accent) ${(100 * t) / (max || 1)}%,#343742 0)`,
        }}
        onChange={(e) => select(Number(e.target.value))}
      />
      <Pick label="Playback speed" value={speed} set={setSpeed} options={['0.5×', '1×', '2×', '4×']} />
    </div>
  )
}
function App() {
  const [c, setC] = useState(first),
    [tab, setTab] = useState('Playground'),
    [modal, setModal] = useState(''),
    [notice, setNotice] = useState(''),
    [error, setError] = useState('')
  const [pinned, dock] = useState(() => {
    try {
      return localStorage.getItem('webrun-setup') === 'pinned'
    } catch {
      return false
    }
  })
  function pinSetup(value: boolean) {
    dock(value)
    setModal('')
    try {
      localStorage.setItem('webrun-setup', value ? 'pinned' : '')
    } catch {}
  }
  const [compactPanels, setCompactPanels] = useState(() => {
    try {
      return localStorage.getItem('webrun-density') === 'compact'
    } catch {
      return false
    }
  })
  function toggleDensity() {
    setCompactPanels(!compactPanels)
    try {
      localStorage.setItem('webrun-density', compactPanels ? 'standard' : 'compact')
    } catch {}
  }
  const [trial, setTrial] = useState<Run>()
  const [mobile, setMobile] = useState(false)
  const [runs, setRuns] = useState<Run[]>([]),
    [active, setActive] = useState(0),
    [compare, setCompare] = useState(-1)
  const [job, setJob] = useState<'' | 'run' | 'sweep'>(''),
    [paused, setPaused] = useState(false)
  const [sweep, setSweep] = useState<Run[]>([]),
    [sweepIDs, ids] = useState<number[]>([])
  const [rev, refresh] = useState(0)
  const [step, seek] = useState<number | null>(null),
    [playing, play] = useState(false),
    [node, setNode] = useState(0)
  const [view, show] = useState<View>(),
    [tick, setTick] = useState(0)
  const w = useRef<Worker | null>(null),
    inspector = useRef<Worker | null>(null),
    serial = useRef(0),
    pending = useRef(false),
    forkPending = useRef(false)
  const run = runs.find((r) => r.id === active) ?? runs[0],
    other = runs.find((r) => r.id === compare)
  const current = run?.c ?? first,
    g = useMemo(() => compile(current), [current])
  const max = run ? last(run) : 0,
    t = Math.min(max, step ?? max)
  const go = (value: number) => {
    seek(value >= max ? null : Math.max(0, value))
  }
  const busy = !!job
  const [mobileConfig, setMobileConfig] = useState(false)
  const [metrics, setMetrics] = useState<Metric[]>(() => {
    try {
      const raw = JSON.parse(localStorage.getItem('webrun-metrics') ?? '[]')
      return Array.isArray(raw)
        ? raw.filter((m) => typeof m?.expr === 'string' && typeof m?.name === 'string')
        : []
    } catch {
      return []
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem('webrun-metrics', JSON.stringify(metrics))
    } catch {
      /* private browsing */
    }
  }, [metrics])
  const [editing, editMetric] = useState<Metric>()
  const [stride, sample] = useState(5)
  const trace = useTrace(run, metrics, stride, tab === 'Metrics')
  const reference = useTrace(other, metrics, stride, tab === 'Metrics')
  function track(metric?: Metric) {
    play(false)
    editMetric(metric)
    setModal('metric')
  }
  function saveMetric(m: Metric) {
    const others = metrics.filter((v) => v !== editing)
    if (others.some((v) => v.expr === m.expr)) throw Error('That formula is already pinned.')
    setMetrics(
      editing && metrics.includes(editing)
        ? metrics.map((v) => (v === editing ? m : v))
        : [...metrics, m],
    )
    changeTab('Metrics')
  }
  const [hasGPU, setGPU] = useState(false)
  const [recoverable, recover] = useState(false)
  const [savedCount, remember] = useState(0)
  const storageError = () => say('Local storage unavailable. Export results before closing this tab.')
  async function restoreSweep() {
    try {
      const group = await restore()
      setSweep(group)
      say(
        group.some((r) => r.legacy)
          ? 'Older results are available for export. Continue to recompute them with the new engine.'
          : 'Restored saved results. Continue to finish missing trials.',
      )
    } catch (e) {
      setError(String(e))
    }
  }
  function say(message: string) {
    setNotice(message)
    setTimeout(() => setNotice((n) => (n === message ? '' : n)), 5000)
  }
  function changeTab(name: string) {
    setTab(name)
    setMobile(false)
    setMobileConfig(false)
    play(false)
  }
  function openRun(r: Run) {
    setActive(r.id)
    setC(r.c)
    setCompare(-1)
    setNode(0)
    seek(null)
    show(undefined)
    changeTab('Playground')
    setModal('')
  }
  function handlePause() {
    w.current?.postMessage({ type: 'pause', value: !paused })
    setPaused(!paused)
  }
  function cancel() {
    if (job === 'run' && w.current) {
      w.current.postMessage({ type: 'stop' })
      setPaused(false)
      say('Stopping at the next checkpoint…')
      return
    }
    w.current?.terminate()
    w.current = null
    if (job === 'sweep')
      sweep.forEach((r) => {
        if (!r.done) r.cancelled = true
      })
    setJob('')
    setPaused(false)
    ids([])
    say('Stopped. Completed results kept.')
  }
  function execute(list: Run[], isSweep = false, start?: State, previous?: Run, keep = false) {
    function rollback() {
      if (previous) {
        setRuns((all) => all.map((v) => (v.id === previous.id ? previous : v)))
        setC((draft) => (draft === list[0].c ? previous.c : draft))
      }
    }
    w.current?.terminate()
    const runner = worker()
    w.current = runner
    setJob(isSweep ? 'sweep' : 'run')
    setPaused(false)
    setError('')
    const map = new Map(list.map((r) => [r.id, r]))
    let timer = 0
    const repaint = () => {
      if (!timer)
        timer = requestAnimationFrame(() => {
          timer = 0
          refresh((x) => x + 1)
        })
    }
    function finish() {
      if (runner === w.current) {
        setJob('')
        setPaused(false)
        ids([])
        repaint()
        runner.terminate()
        w.current = null
      }
    }
    runner.onerror = (e) => {
      rollback()
      for (const r of list)
        if (!r.done) {
          r.error = e.message || 'Training worker failed'
          r.done = true
        }
      setError(e.message || 'Training worker failed')
      finish()
    }
    runner.onmessage = ({ data: d }) => {
      if (w.current !== runner) return
      if (d.type === 'active') {
        ids(d.ids)
        return
      }
      if (d.type === 'fallback') {
        say('Using WASM · ' + d.message)
        return
      }
      if (d.type === 'end') {
        finish()
        return
      }
      if (d.type === 'error') {
        rollback()
        for (const id of d.ids) {
          const r = map.get(id)!
          r.error = d.message
          r.done = true
        }
        setError(d.message)
        repaint()
        return
      }
      const r = map.get(d.id)!
      if (d.type === 'restart') {
        r.rows = r.rows.filter((row) => row.t < (start?.t ?? 0))
        r.states = r.states.filter((state) => state.t < (start?.t ?? 0))
        r.done = false
        r.divergent = false
        return
      }
      if (previous && d.rows[0]?.t === start!.t) {
        // The endpoint was already measured, including optional validation and curvature.
        // Resume with its original stalled fraction and only append new points.
        d.rows.shift()
        d.states = d.states.filter((s: State) => s.t !== start!.t)
      }
      r.rows.push(...d.rows)
      r.states.push(...d.states)
      r.profile = combineProfile(previous?.profile, d.profile)
      r.path = d.path
      r.ms = d.ms + (previous?.ms ?? 0)
      r.done = d.done
      if (d.cancelled) {
        r.cancelled = true
        say('Stopped at step ' + last(r) + '. Use Train more to continue.')
      }
      r.divergent = d.divergent
      if (isSweep && r.done) persist([r]).catch(storageError)
      if (!isSweep && r.done && !r.divergent && (r.id !== 1 || previous))
        saveCheckpoint(r)
          .then(() => recover(true))
          .catch(storageError)
      repaint()
    }
    runner.postMessage({
      list: list.map(({ id, c }) => ({ id, c, keep })),
      sweep: isSweep,
      start,
      prioritize: isSweep && list.length === 2304,
    })
  }
  function launch(config = c, from?: State, parent?: Run) {
    if (busy) return
    try {
      validate(config)
      const r = makeRun(++serial.current, config)
      if (from && parent) {
        r.parent = parent.id
        r.fork = from.t
        r.ancestry = (parent.ancestry ?? []).filter((a) => a.stop <= from.t)
        if (from.t > 0 && r.ancestry.at(-1)?.stop !== from.t) {
          const phase = parent.ancestry?.find((a) => from.t < a.stop)
          r.ancestry.push({ stop: from.t, c: phase?.c ?? parent.c, path: phase?.path ?? parent.path })
        }
        r.rows = parent.rows.filter((m) => m.t < from.t)
        r.states = parent.states.filter((s) => s.t < from.t)
      }
      setRuns((old) => {
        const estimated = compile(config).traceBytes
        let size = config.record === 'Full' ? estimated : Math.min(estimated, 64e6)
        return [
          r,
          ...old.filter((prev, i) => {
            size += prev.states.reduce((a, s) => a + s.buf.byteLength, 0)
            return prev === parent || (i < 39 && size <= 450e6)
          }),
        ]
      })
      openRun(r)
      if (parent) setCompare(parent.id)
      execute([r], false, from)
    } catch (e) {
      setError((e as Error).message)
    }
  }
  function trainMore(config: Config) {
    if (busy || !run) return
    try {
      validate(config)
      const extended = extendRun(run, config)
      setRuns((old) => old.map((v) => (v === run ? extended : v)))
      if (JSON.stringify(c) === JSON.stringify(run.c)) setC(config)
      seek(null)
      play(false)
      setModal('')
      execute([extended], false, run.states.at(-1), run)
    } catch (e) {
      setError(String(e))
    }
  }
  function loadSaved(r: Run) {
    const copy = { ...r, id: ++serial.current, parent: undefined }
    setRuns((old) => [copy, ...old.slice(0, 39)])
    openRun(copy)
  }
  async function restoreLast() {
    try {
      const r = await readCheckpoint()
      if (!r) throw Error('No saved checkpoint')
      validate(r.c)
      loadSaved(r)
      say('Restored the last checkpoint and recorded measurements.')
    } catch (e) {
      setError(String(e))
    }
  }
  function startSweep(configs: Config[], reuse: boolean) {
    if (busy) return
    const cache = new Map(
      sweep.filter((r) => r.done && !r.error && !r.legacy).map((r) => [JSON.stringify(r.c), r]),
    )
    const group = configs.map((v, i) => {
      const previous = reuse && cache.get(JSON.stringify(v))
      return previous ? { ...previous, id: i + 1 } : makeRun(i + 1, v)
    })
    setSweep(group)
    persist(group, true).catch(storageError)
    const order = group.filter((r) => !r.done)
    if (group.length === 2304) {
      const selected = new Set(expand(configs[0], pilot).map((o) => JSON.stringify(o)))
      order.sort(
        (a, b) => Number(selected.has(JSON.stringify(b.c))) - Number(selected.has(JSON.stringify(a.c))),
      )
    }
    if (order.length) {
      let total = 0
      for (const c of configs) {
        total += (2 * compile({ ...c, record: 'Replay' }).traceBytes) / (c.steps + 1)
        if (total > 64e6) break
      }
      execute(order, true, undefined, undefined, total <= 64e6)
    } else say('All runs already completed')
  }
  function inspectRun(r: Run) {
    if (busy) {
      say('Stop the active job or wait for completion before replaying.')
      return
    }
    if (r.states.at(-1)?.t === r.c.steps) {
      loadSaved({ ...r, c: { ...r.c, record: 'Replay' } })
      say('Opened saved sweep checkpoints and measurements.')
      return
    }
    launch({ ...r.c, backend: r.path === 'WebGPU' ? 'WebGPU' : 'WASM', record: 'Auto' })
    say('Replaying this configuration with tensor history')
  }
  useEffect(() => {
    readCheckpoint(true)
      .then((v) => recover(!!v))
      .catch(() => {})
    saved()
      .then(remember)
      .catch(() => {})
    navigator.gpu
      ?.requestAdapter()
      .then((a) => setGPU(!!a))
      .catch(() => {})
    // Shared experiments require an explicit launch so a link cannot start a large job.
    launch(base)
    if (location.hash) {
      setC(first)
      say(
        first === base
          ? 'Could not load shared config'
          : 'Shared settings loaded. Run training to apply.',
      )
    }
    return () => {
      w.current?.terminate()
      inspector.current?.terminate()
    }
  }, [])
  const key = `${run?.id}-${t}-${node}-${tab}`
  const currentKey = useRef(key)
  currentKey.current = key
  const inspectorRef = useRef<(d: any) => void>(() => {})
  inspectorRef.current = (d) => {
    pending.current = false
    if (d.type === 'inspectError') {
      setError(d.message)
      forkPending.current = false
      return
    }
    if (d.type === 'fork') {
      forkPending.current = false
      const payload = forkConfig.current
      if (payload && run && d.key === currentKey.current) launch(payload, d.state, run)
      return
    }
    if (currentKey.current === d.key) show(d.result)
    else setTick((x) => x + 1)
  }
  const forkConfig = useRef<Config | null>(null)
  function requestView(fork?: Config) {
    if (!run?.states.length) return
    if (!inspector.current) {
      const v = worker()
      v.onmessage = (e) => inspectorRef.current(e.data)
      v.onerror = (e) => {
        pending.current = false
        forkPending.current = false
        v.terminate()
        inspector.current = null
        setError(e.message)
      }
      inspector.current = v
    }
    const start = run.states.findLast((s) => s.t <= t)
    if (!start) return
    pending.current = true
    const original = configAt(run, t)
    inspector.current.postMessage({
      type: fork ? 'fork' : 'view',
      c: original,
      t,
      id: node,
      key,
      path: run.ancestry?.find((a) => t < a.stop)?.path ?? run.path,
      start,
      surface: tab === 'Playground' && !fork,
      edges: tab === 'Graph',
    })
  }
  useEffect(() => {
    if (
      (tab !== 'Playground' && tab !== 'Graph') ||
      !run?.states.length ||
      pending.current ||
      forkPending.current
    )
      return
    const id = setTimeout(() => requestView(), playing ? 0 : 14)
    return () => clearTimeout(id)
  }, [key, tick, run?.states.length, job])
  function fork(config: Config) {
    try {
      validate(config)
      setModal('')
      const exact = run.states.find((s) => s.t === t)
      if (exact) launch(config, exact, run)
      else {
        forkPending.current = true
        forkConfig.current = config
        requestView(config)
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }
  useEffect(() => {
    function keys(e: KeyboardEvent) {
      if (modal) return
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault()
        if (busy) handlePause()
        else if (tab === 'Sweeps')
          document.querySelector<HTMLButtonElement>('#sweep-action .primary')?.click()
        else if (tab === 'Graph' || tab === 'Playground' || tab === 'Metrics') launch()
        return
      }
      if ((e.target as HTMLElement).closest('input,select,textarea,button')) return
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        go(t + (e.key === 'ArrowRight' ? 1 : -1))
        e.preventDefault()
      }
    }
    window.addEventListener('keydown', keys)
    return () => window.removeEventListener('keydown', keys)
  })
  async function share() {
    const url = location.href.split('#')[0] + '#' + encodeURIComponent(JSON.stringify(c))
    try {
      await navigator.clipboard.writeText(url)
      say('Configuration link copied')
    } catch {
      prompt('Copy this experiment link', url)
    }
  }
  const primary = (
    <Primary
      busy={busy}
      paused={paused}
      start={() => launch()}
      pause={handlePause}
      cancel={cancel}
      label="Run training"
    />
  )
  const chartTab = tab === 'Playground' || tab === 'Graph' || tab === 'Metrics'
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <img src={import.meta.env.BASE_URL + 'logo.svg'} alt="" />
          Webrun
        </div>
        <nav className={mobile ? 'open' : ''}>
          {tabs.map((name, i) => {
            const Icon = [Activity, Grid2x2, Network, ChartNoAxesCombined, Gauge, History][i]
            return (
              <button
                key={name}
                onClick={() => changeTab(name)}
                className={name === tab ? 'active' : ''}
              >
                <Icon />
                {name}
                {name === 'Metrics' && metrics.length > 0 && (
                  <small aria-hidden="true" className="metric-count">
                    {metrics.length}
                  </small>
                )}
                {name === 'Sweeps' && job === 'sweep' && <i className="dirty" />}
              </button>
            )
          })}
        </nav>
        <button className="mobile-nav" onClick={() => setMobile(!mobile)}>
          <Menu />
          {tab}
          <ChevronDown />
        </button>
        <div className="spacer" />
        <button
          className="setup-trigger"
          title="Run setup"
          aria-label="Run setup"
          onClick={() => {
            setTrial(undefined)
            setMobile(false)
            play(false)
            setModal('setup')
          }}
        >
          <Sigma />
          <span>Run setup</span>
        </button>
        <button
          className="device"
          title={`${hasGPU ? 'WebGPU available' : 'WebGPU not detected'} · Change execution device`}
          onClick={() => setModal('Precision')}
        >
          <span /> {run?.path || 'WASM'}
          <ChevronDown size={13} />
        </button>
        <span className="vr" />
        <button title="Share configuration" className="icon" onClick={share}>
          <Share2 />
        </button>
        <button
          title="Export run CSV"
          className="icon"
          disabled={!run?.rows.length}
          onClick={() => download('run-' + active + '.csv', csv([run]))}
        >
          <Download />
        </button>
        <a
          className="icon"
          title="Project on GitHub"
          href="https://github.com/marbinner/webrun"
          target="_blank"
          rel="noreferrer"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 1a11 11 0 0 0-3.48 21.44c.55.1.75-.24.75-.53v-2.04c-3.06.67-3.71-1.3-3.71-1.3-.5-1.27-1.22-1.61-1.22-1.61-1-.69.07-.67.07-.67 1.1.08 1.69 1.14 1.69 1.14.98 1.68 2.57 1.2 3.2.92.1-.71.39-1.2.7-1.48-2.44-.28-5.01-1.22-5.01-5.44 0-1.2.43-2.18 1.13-2.95-.11-.28-.49-1.4.11-2.91 0 0 .93-.3 3.03 1.13a10.8 10.8 0 0 1 5.5 0c2.1-1.43 3.03-1.13 3.03-1.13.6 1.51.22 2.63.11 2.91.7.77 1.13 1.75 1.13 2.95 0 4.23-2.58 5.16-5.03 5.43.4.34.75 1.01.75 2.04v3.01c0 .29.2.64.76.53A11 11 0 0 0 12 1Z" />
          </svg>
        </a>
      </header>
      <div className="shell">
        {chartTab && (
          <>
            <div className={'sidewrap ' + (mobileConfig ? 'opened' : '')}>
              {pinned && run && (
                <div className="dock-wrap sidebar">
                  <Suspense fallback={<p>Loading equations…</p>}>
                    <Dock run={run} step={t} unpin={() => pinSetup(false)} />
                  </Suspense>
                  <div className="sidebar-foot">{primary}</div>
                </div>
              )}
              <Controls
                c={c}
                change={setC}
                open={setModal}
                primary={primary}
                dirty={JSON.stringify(current) !== JSON.stringify(c)}
              />
            </div>
            {mobileConfig && (
              <button title="Close controls" className="scrim" onClick={() => setMobileConfig(false)} />
            )}
          </>
        )}
        {chartTab && run && (
          <main className={'workspace' + (compactPanels && tab !== 'Graph' ? ' compact-panels' : '')}>
            <div className="runbar">
              <button
                className="config-mobile icon"
                aria-label="Edit experiment"
                title="Edit experiment"
                onClick={() => setMobileConfig(true)}
              >
                <Settings2 />
                <span>Setup</span>
              </button>
              <button className="run-title" onClick={() => setModal('runs')}>
                {runName(run.id)}
                <ChevronDown />
              </button>
              <span
                className={
                  'status ' + (run.divergent || run.error ? 'warn' : run.cancelled ? 'cancelled' : '')
                }
              >
                <i />
                {paused && job === 'run' ? 'Paused' : status(run)}
              </span>
              <span className="meta">
                <span className="vr" />
                {names[current.dataset]}
                <em>·</em>
                {current.model}
                <em>·</em>
                {compact(g.count)} params<em>·</em>
                {current.precision}
                {run.done && (
                  <>
                    <em>·</em>
                    {elapsed(run.ms)}
                  </>
                )}
              </span>
              <span className="spacer" />
              <div className="run-actions">
                {tab !== 'Graph' && (
                  <button
                    className="secondary density"
                    aria-label="Compact panels"
                    aria-pressed={compactPanels}
                    title={compactPanels ? 'Restore standard panel size' : 'Fit more panels on screen'}
                    onClick={toggleDensity}
                  >
                    <Grid3x3 />
                    Compact
                  </button>
                )}
                <button
                  className="secondary extend-button"
                  disabled={
                    busy ||
                    !run.done ||
                    run.divergent ||
                    !!run.error ||
                    run.states.at(-1)?.t !== max ||
                    max >= 10000
                  }
                  title={
                    max >= 10000
                      ? 'This run has reached the 10,000 step limit'
                      : 'Resume from the final checkpoint'
                  }
                  onClick={() => {
                    play(false)
                    setModal('extend')
                  }}
                >
                  <StepForward />
                  Train more
                </button>
                <button
                  className={'secondary ' + (other ? 'highlight' : '')}
                  onClick={() => (other ? setCompare(-1) : setModal('compare'))}
                >
                  <GitCompare />
                  {other ? runName(other.id) : 'Compare'}
                  {other && <X />}
                </button>
                <button
                  className="secondary"
                  disabled={busy || !run.states.length || t === 10000}
                  onClick={() => {
                    play(false)
                    setModal('fork')
                  }}
                >
                  <GitFork />
                  Fork
                </button>
              </div>
            </div>
            {tab === 'Metrics' ? (
              <Metrics
                run={run}
                other={other}
                metrics={metrics}
                set={setMetrics}
                trace={trace}
                reference={reference}
                step={t}
                go={go}
                stride={stride}
                sample={sample}
                edit={track}
                g={g}
                openGraph={() => changeTab('Graph')}
              />
            ) : tab === 'Graph' ? (
              <Inspector
                graph={g}
                run={run}
                step={t}
                node={node}
                select={setNode}
                view={view}
                track={track}
                open={() => setModal('Graph builder')}
              />
            ) : (
              <Dashboard key={active} run={run} other={other} t={t} select={go} view={view} />
            )}
            <Timeline t={t} max={max} select={go} playing={playing} toggle={() => play((v) => !v)} />
          </main>
        )}
        <div style={{ display: tab === 'Sweeps' ? 'contents' : 'none' }}>
          <Sweeps
            visible={tab === 'Sweeps'}
            savedCount={savedCount}
            restore={restoreSweep}
            draft={c}
            group={sweep}
            running={job === 'sweep'}
            paused={paused}
            active={sweepIDs}
            busy={busy}
            inspect={inspectRun}
            setup={(r) => {
              setTrial({ ...r, c: { ...r.c, record: 'Replay' } })
              setModal('setup')
            }}
            start={startSweep}
            pause={handlePause}
            cancel={cancel}
            rev={rev}
          />
        </div>
        {run && (
          <Performance
            visible={tab === 'Performance'}
            current={run}
            sweep={sweep}
            draft={c}
            busy={busy}
            gpu={hasGPU}
            settings={() => setModal('Precision')}
          />
        )}
        {tab === 'History' && (
          <main className="page">
            <div className="page-head">
              <div>
                <h1>Run history</h1>
                <p>
                  Recent runs in this tab. The latest completed training checkpoint is also saved on this
                  device when storage is available.
                </p>
              </div>
              {recoverable && (
                <button className="secondary" disabled={busy} onClick={restoreLast}>
                  Restore last run
                </button>
              )}
              <button
                className="secondary"
                onClick={() => {
                  setRuns([run])
                  setCompare(-1)
                }}
              >
                <Trash2 />
                Clear others
              </button>
            </div>
            <RunList runs={runs} select={openRun} disabled={busy} />
          </main>
        )}
      </div>
      {modal === 'setup' && (
        <Suspense
          fallback={
            <Modal name="Run setup" close={() => setModal('')}>
              <div className="dialog-body">Formatting equations…</div>
            </Modal>
          }
        >
          <RunSetup
            pin={chartTab && !trial && !pinned ? () => pinSetup(true) : undefined}
            run={trial ?? run}
            trial={!!trial}
            draft={c}
            other={trial ? undefined : other}
            step={trial ? last(trial) : t}
            close={() => setModal('')}
          />
        </Suspense>
      )}
      {modal === 'extend' && <ContinueTraining run={run} close={() => setModal('')} go={trainMore} />}
      {modal === 'metric' && (
        <MetricEditor g={g} c={current} initial={editing} close={() => setModal('')} add={saveMetric} />
      )}
      {['settings', 'json', 'Graph builder', 'Precision', 'Data', 'Learning', 'Recording'].includes(
        modal,
      ) ? (
        <Advanced
          section={modal}
          code={modal === 'json'}
          initial={c}
          save={setC}
          close={() => setModal('')}
        />
      ) : null}
      {modal === 'fork' && <Fork c={configAt(run, t)} t={t} close={() => setModal('')} go={fork} />}
      {(modal === 'runs' || modal === 'compare') && (
        <Modal
          name={modal === 'runs' ? 'Select run' : 'Compare with ' + runName(active)}
          close={() => setModal('')}
          wide
        >
          <div className="dialog-body">
            {modal === 'compare' && runs.length === 1 && (
              <>
                <p>
                  Run another experiment or fork the current trajectory. The two runs will appear
                  together on each chart.
                </p>
                <button
                  className="primary"
                  disabled={busy || !run.states.length || t === 10000}
                  onClick={() => {
                    play(false)
                    setModal('fork')
                  }}
                >
                  <GitFork />
                  Fork current run
                </button>
              </>
            )}
            <RunList
              runs={runs.filter((x) => modal === 'runs' || x.id !== active)}
              disabled={busy && modal === 'runs'}
              select={(r) => {
                if (modal === 'runs') openRun(r)
                else {
                  setCompare(r.id)
                  if (tab !== 'Metrics') changeTab('Playground')
                  setModal('')
                }
              }}
            />
          </div>
        </Modal>
      )}
      {(notice || error) && (
        <div className={'toast ' + (error ? 'error' : '')} role={error ? 'alert' : 'status'}>
          {error ? <CircleAlert /> : <Check />}
          {error || notice}
          <button
            className="icon"
            title="Dismiss"
            onClick={() => {
              setError('')
              setNotice('')
            }}
          >
            <X />
          </button>
        </div>
      )}
    </div>
  )
}
function RunList({
  runs,
  select,
  disabled,
}: {
  runs: Run[]
  select: (r: Run) => void
  disabled: boolean
}) {
  return (
    <div className="runs">
      {runs.map((r) => (
        <button key={r.id} disabled={disabled} onClick={() => select(r)}>
          <div>
            <b>{runName(r.id)}</b>
            <small>
              {status(r)}
              {r.parent ? ' · from #' + r.parent + ' at ' + r.fork : ''}
            </small>
          </div>
          <div>
            {names[r.c.dataset]} · {r.c.model} {r.c.depth} × {r.c.width}
            <small>
              {r.c.optimizer} · η {fmt(r.c.lr, 6)} · seed {r.c.seed}
            </small>
          </div>
          <div>
            {r.c.precision}
            <small>
              {r.path} · {elapsed(r.ms)}
            </small>
          </div>
          <div>
            {fmt(r.rows.at(-1)?.val)}
            <small>Validation loss</small>
          </div>
          <ChevronRight />
        </button>
      ))}
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
