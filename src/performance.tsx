import { useEffect, useRef, useState } from 'react'
import { Cpu, Play, Settings2, Download, Square, Timer, ChartNoAxesColumn } from 'lucide-react'
import { type Config, base } from './config'
import { type Profile, cpuLimit, memoryBudget } from './execution'
import { download } from './export'
import { compact, fmt, elapsed, bytes } from './format'
import { compatible, laneLimit } from './gpu-layout'
import { compile, validate } from './graph'
import { Pick, Hint, palette } from './plots'
import { type Trainer } from './protocol'
import { type Run, runName } from './run'
import { trainingWorker } from './workers'

type Bench = {
  backend: string
  probes: boolean
  wall: number
  throughput: number
  parallel: number
  loss: number
  probePath: string
}
function breakdown(p: Profile) {
  const sections: [string, number][] = [
    ['Training', p.train],
    ['Hessian probes', p.probe],
    ['Validation', p.validate],
    ['State copies', p.record],
    ['Setup', p.setup],
  ]
  sections.push(['Other time', Math.max(0, p.wall - sections.reduce((s, v) => s + v[1], 0))])
  return sections
}
function ms(t: number) {
  return t < 0.05 ? '< 0.05 ms' : t < 1000 ? fmt(t, 2) + ' ms' : elapsed(t)
}
function Report({ run }: { run: Run }) {
  const p = run.profile
  if (!p) return <p>Waiting for timing data from the worker.</p>
  const parts = breakdown(p),
    step = run.rows.at(-1)?.t ?? 0
  return (
    <>
      <div className="timing-summary">
        {[
          [run.path, 'Device'],
          [ms(p.wall), 'Worker time'],
          [
            fmt((1000 * Math.max(0, step - (run.fork ?? 0)) * p.lanes) / Math.max(0.01, p.wall), 1),
            'Steps / second',
          ],
          [bytes(p.memory), 'Graph budget'],
        ].map(([v, k]) => (
          <div key={k}>
            <small>{k}</small>
            <b>{v}</b>
          </div>
        ))}
      </div>
      <div className="timing-bar">
        {parts.map(([k, t], i) => (
          <span key={k} title={k + ' · ' + ms(t)} style={{ background: palette[i], flex: t }} />
        ))}
      </div>
      {parts.map(([k, t], i) => (
        <div className="timing-row" key={k}>
          <span style={{ background: palette[i] }} />
          {k}
          {i === 1 && <small>{p.probePath}</small>}
          <div className="spacer" />
          <b>{t ? ms(t) : '—'}</b>
          <small>{fmt((100 * t) / Math.max(0.01, p.wall), 1)}%</small>
        </div>
      ))}
      <p>
        {p.reason}.{' '}
        {run.path === 'WebGPU'
          ? p.lanes + ' GPU lane' + (p.lanes === 1 ? '' : 's') + '. '
          : p.threads + ' CPU worker' + (p.threads === 1 ? '' : 's') + '. '}
        {p.calibration && (
          <>
            Warm step per lane · CPU {ms(p.calibration.cpu)} · GPU {ms(p.calibration.gpu)}.
          </>
        )}
      </p>
    </>
  )
}
const workloads = ['Current settings', 'Tiny MLP', 'Wide MLP']
export function Performance({
  current,
  sweep,
  draft,
  busy,
  gpu,
  settings,
  visible,
}: {
  visible: boolean
  current: Run
  sweep: Run[]
  draft: Config
  busy: boolean
  gpu: boolean
  settings: () => void
}) {
  const [work, setWork] = useState(workloads[0]),
    [results, setResults] = useState<Bench[]>([]),
    [stage, progress] = useState(''),
    [error, fail] = useState(''),
    [source, select] = useState('Current run')
  const runner = useRef<Trainer | null>(null)
  useEffect(() => () => runner.current?.terminate(), [])
  useEffect(() => {
    if (work === workloads[0]) {
      stop()
      setResults([])
      fail('')
    }
  }, [draft])
  useEffect(() => {
    if (busy || !visible) stop()
  }, [busy, visible])
  if (!visible) return null
  const selected =
    source === 'Latest trial' ? (sweep.findLast((r) => r.done && !!r.profile) ?? current) : current
  const input =
    work === workloads[0] ? draft : { ...base, width: work === workloads[1] ? 8 : 128, depth: 2 }
  let g,
    warning = ''
  try {
    g = validate({ ...input, record: 'Replay' })
  } catch (e) {
    warning = String(e)
  }
  const c = {
    ...input,
    record: 'Replay',
    steps: Math.min(40, input.steps),
    probeSize: Math.min(input.size, input.probeSize || input.size, 128),
    iters: Math.min(input.iters, 8),
  }
  const group = g && g.count <= 100000 ? 4 : 1
  const available = g && compatible(c) && laneLimit(c, g) > 0 && gpu
  const backends = available ? ['WASM', 'WebGPU'] : ['WASM']
  function stop() {
    runner.current?.terminate()
    runner.current = null
    progress('')
  }
  function start() {
    const queue = backends.flatMap((backend) => [false, true].map((probes) => ({ backend, probes })))
    setResults([])
    fail('')
    function next() {
      const candidate = queue.shift()
      if (!candidate) {
        stop()
        return
      }
      const { backend, probes } = candidate
      progress(backend + ' · ' + (probes ? 'probes on' : 'probes off'))
      const t0 = performance.now()
      const w = trainingWorker()
      runner.current = w
      let loss = 0,
        completed = 0,
        profile: Profile
      function abort(msg: string) {
        stop()
        fail(msg)
      }
      w.onerror = (e) => abort(e.message)
      w.onmessage = ({ data: d }) => {
        if (w !== runner.current) return
        if (d.type === 'error') {
          abort(d.message)
          return
        }
        if (d.type === 'progress' && d.done) {
          if (d.divergent) {
            abort('Benchmark diverged. Try a lower learning rate.')
            return
          }
          profile = d.profile
          loss += d.rows.at(-1)!.loss
          completed++
        }
        if (d.type === 'end') {
          const wall = performance.now() - t0
          w.terminate()
          if (completed !== group) {
            abort('Incomplete benchmark.')
            return
          }
          setResults((prev) => [
            ...prev,
            {
              backend,
              probes,
              wall,
              throughput: (c.steps * group * 1000) / wall,
              parallel: Math.max(profile.threads, profile.lanes),
              loss: loss / group,
              probePath: profile.probePath,
            },
          ])
          next()
        }
      }
      w.postMessage({
        sweep: true,
        list: Array.from({ length: group }, (_, id) => ({
          id,
          c: {
            ...c,
            backend,
            seed: (c.seed + id) % 100000000,
            probe: probes ? Math.max(1, Math.ceil(c.steps / 2)) : 0,
          },
        })),
      })
    }
    next()
  }
  return (
    <main className="page perf">
      <div className="page-head">
        <div>
          <h1>Performance</h1>
          <p>Inspect training time and benchmark the devices available in this browser.</p>
        </div>
        <button className="secondary" onClick={settings}>
          <Settings2 />
          Device settings
        </button>
      </div>
      <div className="perf-grid">
        <section className="pane">
          <div className="perf-title">
            <Timer />
            <h2>Run profile</h2>
            <Hint text="Worker wall clock includes scheduling and pauses. GPU training includes submission and readback. Graph budget estimates CPU graph and probe storage. Timings are shared by all GPU lanes." />
            <div className="spacer" />
            {sweep.some((r) => r.profile) && (
              <Pick
                label="Profile source"
                options={['Current run', 'Latest trial']}
                value={source}
                set={select}
              />
            )}
          </div>
          <p>
            {selected === current ? runName(selected.id) : 'Trial #' + selected.id} ·{' '}
            {selected.c.dataset} · {selected.c.model} ·{' '}
            {compact(compile({ ...selected.c, record: 'Replay' }).count)} parameters ·{' '}
            {selected.c.precision}
          </p>
          <Report run={selected} />
        </section>
        <section className="pane">
          <div className="perf-title">
            <ChartNoAxesColumn />
            <h2>Device benchmark</h2>
            <div className="spacer" />
            <Pick
              label="Benchmark workload"
              options={workloads}
              value={work}
              set={(x) => {
                stop()
                setWork(x)
                setResults([])
                fail('')
              }}
            />
          </div>
          <p>
            Compare short runs with and without curvature probes. Times include worker startup.
            Benchmarks stay out of History.
          </p>
          {g && (
            <div className="bench-summary">
              <Cpu />
              <div>
                <b>
                  {group} × {c.model} · {compact(g.count)} parameters · {c.precision}
                </b>
                <p>
                  {c.steps} steps · batch {c.batch} · up to {c.iters} iterations on {c.probeSize} samples
                </p>
              </div>
            </div>
          )}
          {!available && (
            <p>
              {gpu
                ? 'The selected configuration uses WASM.'
                : 'No WebGPU adapter detected. WASM is available.'}
            </p>
          )}
          {(warning || error) && <p className="error">{warning || error}</p>}
          <div className="perf-title">
            {stage ? (
              <>
                <button className="secondary" onClick={stop}>
                  <Square />
                  Stop
                </button>
                <span>{stage}</span>
              </>
            ) : (
              <button className="primary" disabled={busy || !!warning} onClick={start}>
                <Play />
                Run benchmark
              </button>
            )}
            <div className="spacer" />
            {results.length > 0 && (
              <button
                className="icon"
                title="Export benchmark"
                onClick={() =>
                  download('benchmark.json', JSON.stringify({ config: c, group, results }, null, 2))
                }
              >
                <Download />
              </button>
            )}
          </div>
          {results.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Device</th>
                    <th>Probes</th>
                    <th>Parallel</th>
                    <th>Elapsed</th>
                    <th>Steps/s</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.backend + String(r.probes)}>
                      <td>{r.backend}</td>
                      <td>{r.probePath}</td>
                      <td>{r.parallel}</td>
                      <td>{ms(r.wall)}</td>
                      <td>{fmt(r.throughput, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
      <div className="engine-note">
        <span className="status">
          <i />
          Browser runtime
        </span>
        <span>WASM · SIMD</span>
        <span>{gpu ? 'WebGPU available' : 'CPU only'}</span>
        {g && <span>Up to {cpuLimit(g)} CPU workers</span>}
        <span>{bytes(memoryBudget())} concurrency budget</span>
      </div>
    </main>
  )
}
