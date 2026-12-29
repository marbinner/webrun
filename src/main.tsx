import { Suspense, lazy, useState, useEffect, useLayoutEffect, useRef, useMemo } from 'react'
import {
  StepForward,
  Grid3x3,
  PanelsTopLeft,
  ChevronDown,
  Check,
  GitFork,
  GitCompare,
  X,
  Settings2,
  PanelLeftOpen,
  CircleAlert,
  Trash2,
} from 'lucide-react'
import { createRoot } from 'react-dom/client'
import { Advanced } from './advanced'
import { usePanelSelection } from './app/PanelPicker'
import { Dashboard } from './app/Dashboard'
import { Timeline } from './app/Timeline'
import { Shortcuts, useKeys } from './app/shortcuts'
import { Header, tabs, type Tab } from './app/Header'
import { RunList, names } from './app/RunList'
import { useInspection } from './app/useInspection'
import { type Metric, useTrace } from './app/useTrace'
import { useTraining } from './app/useTraining'
import { type Config, base, checked, limits } from './config'
import { ContinueTraining } from './continue'
import { Controls, Fork } from './controls'
import { type State } from './engine'
import {
  type Experiment,
  dipExperiment,
  profileExperiments,
  bandMlp,
  bandRnn,
  presetFor,
} from './experiments'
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

const showcases = new Map([
  ['gaussian-dip', dipExperiment],
  ...profileExperiments.map((e): [string, Experiment] => [
    e.config.activation.toLowerCase().replaceAll(' ', '-'),
    e,
  ]),
  ['band-rnn', bandRnn],
  ['band-mlp', bandMlp],
])
function initial() {
  const hash = location.hash.slice(1)
  const showcase = showcases.get(hash)
  if (showcase) return showcase.config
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
  const [hidden, hidePane] = useFlag('webrun-sidebar', 'hidden')
  function pinSetup(value: boolean) {
    hidePane(false)
    dock(value)
    setModal('')
  }
  const panelSelection = usePanelSelection()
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
    [playing, play] = useState<false | 1 | -1>(false),
    [node, setNode] = useState(0)
  const serial = useRef(0)
  const run = runs.find((r) => r.id === active) ?? runs[0],
    other = runs.find((r) => r.id === compare)
  const current = run?.c ?? first,
    g = useMemo(() => compile(current), [current])
  const max = run ? last(run) : 0,
    t = Math.min(max, step ?? max)
  const go = (value: number) => {
    play(false)
    move(value)
  }
  const move = (value: number) => {
    seek(value >= max ? null : Math.max(0, value))
  }
  const [mobileConfig, setMobileConfig] = useState(false)
  useLayoutEffect(() => {
    // On phones the workspace scrolls with the document, including between tabs.
    window.scrollTo(0, 0)
  }, [tab, active])
  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 1011px)')
    const fullNav = window.matchMedia('(min-width: 851px)')
    const closeDrawer = () => setMobileConfig(false)
    const closeNav = () => setMobile(false)
    desktop.addEventListener('change', closeDrawer)
    fullNav.addEventListener('change', closeNav)
    return () => {
      desktop.removeEventListener('change', closeDrawer)
      fullNav.removeEventListener('change', closeNav)
    }
  }, [])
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
    hidePane(false)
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
    if (r.c.timing !== 'Monitor' && r.states.at(-1)?.t === r.c.steps) {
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
    // Only a built-in preset may auto-start. Shared JSON still requires an explicit launch.
    const showcase = first === showcases.get(location.hash.slice(1))?.config
    launch(showcase ? first : base)
    if (location.hash && !showcase) {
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
    playing: !!playing,
    job,
    launch,
    setError,
    close: () => setModal(''),
  })
  const chartTab = tab === 'Playground' || tab === 'Graph' || tab === 'Metrics'
  const canExtend =
    !busy && run?.done && !run.divergent && !run.error && run.states.at(-1)?.t === max && max < 10000
  const canFork = !busy && !!run?.states.length && t < 10000
  function openPanel(name: string) {
    setMobile(false)
    setMobileConfig(false)
    play(false)
    setTrial(undefined)
    setModal(name)
  }
  const toggleComparison = () => (other ? setCompare(-1) : openPanel('compare'))
  const free = !mobile && !mobileConfig
  const inspect = chartTab && free && !!run
  useKeys(
    {
      ...Object.fromEntries(tabs.map(([name], i) => [String(i + 1), () => changeTab(name)])),
      Escape: () => {
        setMobile(false)
        setMobileConfig(false)
        play(false)
      },
      'Mod+Enter': () => {
        if (busy) handlePause()
        else if (tab === 'Sweeps')
          document.querySelector<HTMLButtonElement>('#sweep-action .primary')?.click()
        else if (chartTab) launch()
      },
      '?': () => openPanel('shortcuts'),
      p: free && browsePresets,
      s: free && (() => openPanel('setup')),
      r: inspect && (() => openPanel('runs')),
      c: inspect && toggleComparison,
      f: inspect && canFork && (() => openPanel('fork')),
      t: inspect && canExtend && (() => openPanel('extend')),
    },
    !modal,
  )
  async function share() {
    const hash =
      [...showcases].find(([, preset]) => preset === draftPreset)?.[0] ??
      encodeURIComponent(JSON.stringify(c))
    const url = location.href.split('#')[0] + '#' + hash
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
  const dirty = useMemo(() => JSON.stringify(current) !== JSON.stringify(c), [current, c])
  return (
    <div className="app">
      <Header
        tab={tab}
        changeTab={changeTab}
        mobile={mobile}
        setMobile={(value) => {
          setMobile(value)
          if (value) setMobileConfig(false)
        }}
        metricCount={metrics.length}
        sweeping={job === 'sweep'}
        hasGPU={hasGPU}
        run={run}
        presets={browsePresets}
        setup={() => openPanel('setup')}
        shortcuts={() => openPanel('shortcuts')}
        precision={() => openPanel('Precision')}
        share={share}
      />

      <div className="shell">
        {chartTab && (
          <>
            <div
              id="experiment-pane"
              className={
                'sidewrap' + (mobileConfig ? ' opened' : '') + (hidden && !pinned ? ' hidden-pane' : '')
              }
            >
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
                runPreset={launch}
                busy={busy}
                browse={browsePresets}
                change={setC}
                open={setModal}
                primary={primary}
                dirty={dirty}
                hide={() => hidePane(true)}
                close={() => setMobileConfig(false)}
                revert={() => setC(current)}
              />
            </div>
            {mobileConfig && (
              <div aria-hidden="true" className="scrim" onClick={() => setMobileConfig(false)} />
            )}
          </>
        )}
        {chartTab && run && (
          <main className={'workspace' + (compactPanels && tab !== 'Graph' ? ' compact-panels' : '')}>
            <div className="runbar">
              {hidden && !pinned && (
                <button
                  className="secondary restore-sidebar"
                  aria-controls="experiment-pane"
                  title="Show experiment pane"
                  onClick={() => hidePane(false)}
                >
                  <PanelLeftOpen /> Experiment {dirty && <i className="dirty" />}
                </button>
              )}
              <button
                className="config-mobile icon"
                aria-label="Edit experiment"
                aria-controls="experiment-pane"
                aria-expanded={mobileConfig}
                title="Edit experiment"
                onClick={() => setMobileConfig(true)}
              >
                <Settings2 />
                <span>Experiment</span>
                {dirty && <i className="dirty" />}
              </button>
              <button
                className="run-title"
                title="Switch runs (R)"
                aria-keyshortcuts="R"
                onClick={() => openPanel('runs')}
              >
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
                {tab === 'Playground' && (
                  <button
                    className="secondary choose-panels"
                    aria-haspopup="dialog"
                    title="Choose panels"
                    onClick={() => openPanel('panels')}
                  >
                    <PanelsTopLeft /> Panels
                  </button>
                )}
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
                  disabled={!canExtend}
                  aria-keyshortcuts="T"
                  title={
                    max >= 10000
                      ? 'This run has reached the 10,000 step limit'
                      : 'Resume from the final checkpoint (T)'
                  }
                  onClick={() => openPanel('extend')}
                >
                  <StepForward />
                  Train more
                </button>
                <button
                  className={'secondary ' + (other ? 'highlight' : '')}
                  aria-keyshortcuts="C"
                  onClick={toggleComparison}
                >
                  <GitCompare />
                  {other ? runName(other.id) : 'Compare'}
                  {other && <X />}
                </button>
                <button
                  className="secondary"
                  disabled={!canFork}
                  aria-keyshortcuts="F"
                  onClick={() => openPanel('fork')}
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
                enabled={inspect && !modal}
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
                selection={panelSelection}
                closePicker={modal === 'panels' ? () => setModal('') : undefined}
                graph={g}
                key={active}
                run={run}
                other={other}
                t={t}
                select={go}
                view={surface}
                onVisibility={setSurfaceVisible}
                previewSweep={previewSweep}
              />
            )}
            <Timeline
              t={t}
              max={max}
              select={go}
              advance={move}
              playing={playing}
              play={play}
              enabled={inspect && !modal}
            />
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
          <main className="page history">
            <div className="page-head">
              <div>
                <h1>Run history</h1>
                <p>
                  Select a run to reopen it. This tab keeps recent runs and saves the latest checkpoint
                  locally when storage is available.
                </p>
              </div>
              {recoverable && (
                <button className="secondary" disabled={busy} onClick={restoreLast}>
                  Restore last run
                </button>
              )}
              {runs.length > 1 && (
                <button
                  className="secondary"
                  disabled={busy}
                  onClick={() => {
                    setRuns([run])
                    setCompare(-1)
                  }}
                >
                  <Trash2 />
                  Clear others
                </button>
              )}
            </div>
            <RunList runs={runs} select={openRun} disabled={busy} active={active} />
          </main>
        )}
      </div>
      {modal === 'shortcuts' && <Shortcuts close={() => setModal('')} />}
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
                  disabled={!canFork}
                  aria-keyshortcuts="F"
                  onClick={() => openPanel('fork')}
                >
                  <GitFork />
                  Fork current run
                </button>
              </>
            )}
            <RunList
              active={active}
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
