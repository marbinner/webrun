import { Suspense, lazy, useState, useEffect, useRef, useMemo } from 'react'
import {
  StepForward,
  Grid3x3,
  ChevronDown,
  Check,
  GitFork,
  GitCompare,
  X,
  Settings2,
  CircleAlert,
  Trash2,
} from 'lucide-react'
import { createRoot } from 'react-dom/client'
import { Advanced } from './advanced'
import { Dashboard, Timeline } from './app/Dashboard'
import { Header, type Tab } from './app/Header'
import { RunList, names } from './app/RunList'
import { useInspection } from './app/useInspection'
import { type Metric, useTrace } from './app/useTrace'
import { useTraining } from './app/useTraining'
import { type Config, base, checked, limits } from './config'
import { ContinueTraining } from './continue'
import { Controls, Fork } from './controls'
import { type State } from './engine'
import { type Experiment, presetFor } from './experiments'
import { compact, elapsed } from './format'
import { compile, validate } from './graph'
import { Inspector } from './inspector'
import { Metrics, MetricEditor } from './metrics'
import { Performance } from './performance'
import { useFlag, usePreference } from './preferences'
import {
  type Run,
  makeRun,
  forkRun,
  rememberRun,
  configAt,
  extendRun,
  last,
  runName,
  status,
} from './run'
import { readCheckpoint, saved, restore, persist } from './storage'
import { estimateSweep, planSweep } from './sweep'
import { Sweeps } from './sweeps'
import { Modal, Primary } from './ui'
import './style.css'

const RunSetup = lazy(() => import('./setup'))
const ExperimentLibrary = lazy(() => import('./ExperimentLibrary'))
const Dock = lazy(async () => ({ default: (await import('./setup')).Dock }))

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
function App() {
  const [c, setC] = useState(first),
    [tab, setTab] = useState<Tab>('Playground'),
    [modal, setModal] = useState(''),
    [notice, setNotice] = useState(''),
    [error, setError] = useState('')
  const [pinned, dock] = useFlag('webrun-setup', 'pinned')
  function pinSetup(value: boolean) {
    dock(value)
    setModal('')
  }
  const [compactPanels, setCompactPanels] = useFlag('webrun-density', 'compact', 'standard', true)
  function toggleDensity() {
    setCompactPanels(!compactPanels)
  }
  const [trial, setTrial] = useState<Run>()
  const [mobile, setMobile] = useState(false)
  const [runs, setRuns] = useState<Run[]>([]),
    [active, setActive] = useState(0),
    [compare, setCompare] = useState(-1)
  const [sweep, setSweep] = useState<Run[]>([])
  const [design, setDesign] = useState<{ version: number; initial?: Experiment }>({ version: 0 })
  const draftPreset = useMemo(() => presetFor(c), [c])
  const [step, seek] = useState<number | null>(null),
    [playing, play] = useState(false),
    [node, setNode] = useState(0)
  const serial = useRef(0)
  const run = runs.find((r) => r.id === active) ?? runs[0],
    other = runs.find((r) => r.id === compare)
  const current = run?.c ?? first,
    g = useMemo(() => compile(current), [current])
  const max = run ? last(run) : 0,
    t = Math.min(max, step ?? max)
  const go = (value: number) => {
    seek(value >= max ? null : Math.max(0, value))
  }
  const [mobileConfig, setMobileConfig] = useState(false)
  const [metrics, setMetrics] = usePreference<Metric[]>('webrun-metrics', [], (raw) => {
    const items = JSON.parse(raw)
    return Array.isArray(items)
      ? items.filter((m) => typeof m?.expr === 'string' && typeof m?.name === 'string')
      : []
  })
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
  const { job, paused, sweepIDs, rev, handlePause, cancel, execute } = useTraining(sweep, {
    say,
    setError,
    storageError,
    onCheckpoint: () => recover(true),
    onRollback: (previous, attempt) => {
      setRuns((all) => all.map((v) => (v === attempt ? previous : v)))
      setC((draft) => (draft === attempt.c ? previous.c : draft))
    },
  })
  const busy = !!job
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
  function changeTab(name: Tab) {
    setTab(name)
    setMobile(false)
    setMobileConfig(false)
    play(false)
  }
  function openRun(r: Run) {
    setActive(r.id)
    setC(r.c)
    setCompare(-1)
    const target = presetFor(r.c)?.tensor
    setNode(target ? (compile(r.c).nodes.find((n) => n.name === target)?.id ?? 0) : 0)
    seek(null)
    clearView()
    changeTab('Playground')
    setModal('')
  }
  function launch(config = c, from?: State, parent?: Run) {
    if (busy) return
    try {
      const graph = validate(config)
      const id = ++serial.current
      const r = from && parent ? forkRun(id, config, parent, from) : makeRun(id, config)
      setRuns((old) => rememberRun(old, r, graph.traceBytes, parent))
      openRun(r)
      if (parent) setCompare(parent.id)
      execute([r], { start: from })
    } catch (e) {
      setError((e as Error).message)
    }
  }
  function browsePresets() {
    setMobile(false)
    setMobileConfig(false)
    play(false)
    setModal('presets')
  }
  function loadPreset(config: Config) {
    setC(config)
    changeTab('Playground')
    const narrow = window.matchMedia('(max-width: 1010px)').matches
    setMobileConfig(narrow)
    setModal(pinned && !narrow ? 'settings' : '')
    if (!narrow && !pinned) say('Preset loaded. Run training to apply these settings.')
  }
  function previewSweep(initial: Experiment) {
    setDesign((previous) => ({ version: previous.version + 1, initial }))
    changeTab('Sweeps')
    setModal('')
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
      execute([extended], { start: run.states.at(-1), previous: run })
    } catch (e) {
      setError(String(e))
    }
  }
  function loadSaved(r: Run) {
    const copy = { ...r, id: ++serial.current, parent: undefined }
    setRuns((old) => [copy, ...old.slice(0, limits.recentRuns - 1)])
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
  function startSweep(configs: Config[], reuse: boolean, keep?: boolean) {
    if (busy) return
    try {
      const checkpoints = keep ?? estimateSweep(configs).keep
      const { group, order, priorityCount } = planSweep(configs, reuse ? sweep : [])
      setSweep(group)
      persist(group, true).catch(storageError)
      if (order.length) execute(order, { sweep: true, keep: checkpoints, priorityCount })
      else say('All runs already completed')
    } catch (e) {
      setError(String(e))
    }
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
  }, [])
  const { view, surface, setSurfaceVisible, fork, clearView } = useInspection({
    run,
    t,
    node,
    tab,
    playing,
    job,
    launch,
    setError,
    close: () => setModal(''),
  })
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
      <Header
        tab={tab}
        changeTab={changeTab}
        mobile={mobile}
        setMobile={setMobile}
        metricCount={metrics.length}
        sweeping={job === 'sweep'}
        hasGPU={hasGPU}
        run={run}
        presets={browsePresets}
        setup={() => {
          setTrial(undefined)
          setMobile(false)
          play(false)
          setModal('setup')
        }}
        precision={() => setModal('Precision')}
        share={share}
      />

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
                preset={draftPreset}
                browse={browsePresets}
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
              <Dashboard
                key={active}
                run={run}
                other={other}
                t={t}
                select={go}
                view={surface}
                onVisibility={setSurfaceVisible}
              />
            )}
            <Timeline t={t} max={max} select={go} playing={playing} toggle={() => play((v) => !v)} />
          </main>
        )}
        <div style={{ display: tab === 'Sweeps' ? 'contents' : 'none' }}>
          <Sweeps
            key={design.version}
            initial={design.initial}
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
      {modal === 'presets' && (
        <Suspense
          fallback={
            <Modal name="Experiment presets" close={() => setModal('')}>
              <p className="dialog-body">Loading presets…</p>
            </Modal>
          }
        >
          <ExperimentLibrary
            initial={tab === 'Sweeps' ? design.initial : draftPreset}
            close={() => setModal('')}
            busy={busy}
            run={launch}
            load={loadPreset}
            sweep={previewSweep}
          />
        </Suspense>
      )}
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
createRoot(document.getElementById('root')!).render(<App />)
