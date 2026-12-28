import { useMemo, useState } from 'react'
import { Sigma, ArrowRight, Download, X, Braces, Save, RefreshCw } from 'lucide-react'
import {
  type Config,
  type Axes,
  type Field,
  registry,
  expand,
  mini,
  roundingStudy,
  full,
  pilot,
  study,
  fmt,
  compact,
  base,
  checked,
} from './config'
import { type Run, status, summaryCSV } from './run'
import { Primary, download, Modal, validate, bytes } from './controls'
import { Pick, Hint, Plot, getSeries, palette } from './plots'

const presets = ['Quick', 'Pilot', 'Full', 'Custom']
const scores = [
  'Validation loss',
  'Training loss',
  'Accuracy',
  'Gradient norm',
  'Hessian λmax',
  'Stalled updates',
  'Failure rate',
  'Paired Δ loss',
]
const axesText = (axes: Axes) =>
  Object.fromEntries(Object.entries(axes).map(([k, v]) => [k, v.join(', ')]))
const parsed = (axes: Record<string, string>) =>
  Object.fromEntries(
    Object.entries(axes).map(([k, v]) => [
      k,
      v.split(',').map((x) => {
        if (!x.trim()) throw Error('Enter values for ' + k)
        return typeof base[k as Field] === 'string' ? x.trim() : Number(x.trim())
      }),
    ]),
  ) as Axes

function value(r: Run, score: string) {
  const m = r.rows.at(-1)
  if (!r.done || r.error) return
  if (score === 'Failure rate') return Number(r.divergent)
  if (r.divergent || !m) return
  switch (score) {
    case 'Training loss':
      return m.loss
    case 'Accuracy':
      return m.acc
    case 'Gradient norm':
      return m.grad
    case 'Hessian λmax':
      return m.lambda
    case 'Stalled updates':
      return m.stalled
    default:
      return m.val
  }
}
function summarize(rs: Run[], score: string, profile: string) {
  let vals = rs.map((r) => value(r, score)).filter((x): x is number => x != null && Number.isFinite(x))
  let incompletePairs = 0,
    failedPairs = 0
  if (score === 'Paired Δ loss') {
    const pairs = new Map<string, Record<string, Run>>()
    for (const r of rs) {
      if (r.c.precision !== profile && r.c.precision !== 'FP32') continue
      const { precision, ...other } = r.c,
        key = JSON.stringify(other)
      const entry = pairs.get(key) ?? {}
      entry[precision] = r
      pairs.set(key, entry)
    }
    vals = []
    for (const pair of pairs.values()) {
      if (Object.values(pair).some((r) => r.divergent || r.error)) {
        failedPairs++
        continue
      }
      const a = pair.FP32 && value(pair.FP32, 'Validation loss')
      const b = pair[profile] && value(pair[profile], 'Validation loss')
      if (a == null || b == null) incompletePairs++
      else vals.push(b - a)
    }
  }
  vals.sort((a, b) => a - b)
  const n = vals.length
  return {
    median:
      n === 0
        ? undefined
        : score === 'Failure rate'
          ? vals.reduce((v, a) => v + a, 0) / n
          : (vals[Math.floor((n - 1) / 2)] + vals[Math.floor(n / 2)]) / 2,
    n,
    incompletePairs,
    failedPairs,
    min: vals[0],
    max: vals.at(-1),
    done: rs.filter((r) => r.done).length,
    failed: rs.filter((r) => r.divergent).length,
  }
}
function TraceComparison({ runs }: { runs: Run[] }) {
  const [hover, move] = useState<number>(),
    [selected, step] = useState<number>()
  const [metric, set] = useState('Validation loss')
  const rows = runs.filter((r) => r.done && r.rows.length && !r.error)
  if (!rows.length) return null
  const max = Math.max(...rows.map((r) => r.c.steps))
  const key =
    metric === 'Validation loss'
      ? 'val'
      : metric === 'Training loss'
        ? 'loss'
        : metric === 'Gradient norm'
          ? 'grad'
          : 'lambda'
  const series = rows.slice(0, 6).map((r, i) => getSeries(r.rows, key, '#' + r.id, palette[i]))
  return (
    <div className="trace-panel">
      <Plot
        title="Selected runs"
        info={
          'First ' +
          series.length +
          ' completed trials in this cell. Run numbers correspond to the table below.'
        }
        series={series}
        steps={max}
        t={selected ?? max}
        select={step}
        hover={hover}
        onHover={move}
        action={
          <Pick
            label="Selected run metric"
            options={['Validation loss', 'Training loss', 'Gradient norm', 'Hessian λmax']}
            value={metric}
            set={set}
          />
        }
      />
    </div>
  )
}
function Results({
  group,
  active,
  inspect,
  setup,
  busy,
  rev,
}: {
  group: Run[]
  active: number[]
  inspect: (r: Run) => void
  setup: (r: Run) => void
  busy: boolean
  rev: number
}) {
  const [metric, setMetric] = useState(scores[0]),
    [h, setH] = useState<Field>('lr'),
    [v, setV] = useState<Field>(() =>
      new Set(group.map((r) => r.c.precision)).size > 2 ? 'precision' : 'width',
    )
  const [filters, setFilters] = useState<Record<string, string>>({}),
    [selected, setCell] = useState(''),
    [page, setPage] = useState(0)
  const { keys, options } = useMemo(() => {
    const options = Object.fromEntries(
      Object.keys(registry).map((k) => [k, [...new Set(group.map((r) => r.c[k as Field]))]]),
    )
    const keys = (Object.keys(options) as Field[]).filter((k) => options[k].length > 1)
    return { keys, options }
  }, [group])
  const [profile, setProfile] = useState('BF16')
  const choices = options.precision.map(String).filter((p) => p !== 'FP32')
  const target = choices.includes(profile) ? profile : (choices[0] ?? 'BF16')
  const paired = metric === 'Paired Δ loss'
  const varied = keys.filter((k) => !(paired && k === 'precision'))
  const axes = [...new Set<Field>([...varied, 'width', 'lr'])]
  const x = varied.includes(h) ? h : (varied.find((k) => k !== v) ?? h)
  const y =
    varied.includes(v) && x !== v ? v : (varied.find((k) => k !== x) ?? axes.find((k) => k !== x)!)
  const facets = varied.filter((k) => k !== x && k !== y && k !== 'dataset')
  const sets = x === 'dataset' || y === 'dataset' ? ['All datasets'] : options.dataset
  const cells = new Map<string, Run[]>()
  for (const r of group) {
    if (paired && !['FP32', target].includes(r.c.precision)) continue
    if (!facets.every((k) => !filters[k] || filters[k] === 'All' || String(r.c[k]) === filters[k]))
      continue
    const key = [sets.length === 1 ? sets[0] : r.c.dataset, r.c[x], r.c[y]].join('|')
    if (!cells.has(key)) cells.set(key, [])
    cells.get(key)!.push(r)
  }
  const summaries = useMemo(
    () => new Map([...cells].map(([k, rs]) => [k, summarize(rs, metric, target)])),
    [group, rev, filters, metric, x, y, target],
  )
  const available = [...summaries.values()].flatMap((m) => (m.median == null ? [] : [m.median]))
  const lo = Math.min(...available),
    hi = Math.max(...available)
  const label = (n: string | number) => (typeof n === 'string' ? n : fmt(n, 5))
  const display = (n?: number) =>
    n == null
      ? '—'
      : metric === 'Accuracy' || metric === 'Failure rate' || metric === 'Stalled updates'
        ? fmt(n * 100, 1) + '%'
        : fmt(n, 4)
  const chosen = selected && cells.has(selected) ? selected : ''
  const runs = cells.get(chosen) ?? [...cells.values()].flat()
  const sel = summaries.get(chosen)
  const total = Math.ceil(runs.length / 50)
  function axis(val: Field, set: (k: Field) => void, except: Field, title: string) {
    return (
      <label className="axis">
        {title}
        <select
          value={val}
          onChange={(e) => {
            set(e.target.value as Field)
            setCell('')
            setPage(0)
          }}
        >
          {axes
            .filter((k) => k !== except)
            .map((k) => (
              <option key={k} value={k}>
                {registry[k].title}
              </option>
            ))}
        </select>
      </label>
    )
  }
  return (
    <div className="sweep-results">
      <div className="matrix-controls">
        <h3>{metric === 'Failure rate' ? 'Failure rate' : 'Median by setting'}</h3>
        <Pick
          label="Sweep metric"
          value={metric}
          options={scores}
          set={(m) => {
            setMetric(m)
            setCell('')
            setPage(0)
          }}
        />
        <span className="spacer" />
        {axis(x, setH, y, 'X')}
        {axis(y, setV, x, 'Y')}
      </div>
      {facets.length > 0 && (
        <div className="filters">
          {facets.map((k) => (
            <label key={k}>
              {registry[k].title}
              <Pick
                label={'Filter ' + k}
                value={filters[k] || 'All'}
                options={['All', ...options[k].map(String)]}
                set={(z) => {
                  setFilters({ ...filters, [k]: z })
                  setPage(0)
                  setCell('')
                }}
              />
            </label>
          ))}
        </div>
      )}
      {paired && (
        <p>
          {choices.length && options.precision.includes('FP32') ? (
            <>
              <Pick
                label="Compare precision"
                value={target}
                set={(p) => {
                  setProfile(p)
                  setPage(0)
                  setCell('')
                }}
                options={choices}
              />{' '}
              minus FP32 validation loss. Only matched, completed pairs contribute.
            </>
          ) : (
            'Include FP32 and a second precision to compare paired loss.'
          )}
        </p>
      )}
      {options[x].length * options[y].length <= 900 ? (
        sets.map((ds) => (
          <div key={ds} className="heat-section">
            <div className="heat-title">
              <b>{ds}</b>
              <span className="spacer" />
              <span>{display(available.length ? lo : undefined)}</span>
              <i className="heat-scale" />
              <span>{display(available.length ? hi : undefined)}</span>
            </div>
            <div className="heat-scroll">
              <div
                className="heatmap"
                style={{
                  gridTemplateColumns: `minmax(58px,auto) repeat(${options[x].length},minmax(67px,1fr))`,
                }}
              >
                <div />
                {options[x].map((a) => (
                  <span key={a}>{label(a)}</span>
                ))}
                {options[y].map((b) => [
                  <span key={'row' + b}>{label(b)}</span>,
                  ...options[x].map((a) => {
                    const key = [ds, a, b].join('|'),
                      m = summaries.get(key)
                    const level = m?.median == null ? 0 : 0.15 + (0.8 * (m.median - lo)) / (hi - lo || 1)
                    const color = level ? `color-mix(in srgb,#a888ff ${level * 100}%,#21212c)` : ''
                    return (
                      <button
                        key={key}
                        disabled={!m}
                        className={chosen === key ? 'chosen' : ''}
                        title={
                          m ? `${m.done} completed · ${m.failed} diverged · ${m.n} values` : 'Excluded'
                        }
                        style={{ background: color, color: level > 0.7 ? '#120e1c' : undefined }}
                        onClick={() => {
                          setCell(chosen === key ? '' : key)
                          setPage(0)
                        }}
                      >
                        {m?.median == null && m?.failed ? 'Failed' : display(m?.median)}
                        {m && m.failed > 0 && <i />}
                      </button>
                    )
                  }),
                ])}
              </div>
            </div>
          </div>
        ))
      ) : (
        <p>Choose axes with fewer than 900 cells to show the heatmap.</p>
      )}
      <div className="result-header">
        <h3>{chosen ? chosen.split('|').join(' · ') : 'All matching runs'}</h3>
        <span className="dim">{runs.length} runs</span>
        {chosen && (
          <button className="link" onClick={() => setCell('')}>
            Clear selection <X />
          </button>
        )}
        <div className="spacer" />
        {total > 1 && (
          <>
            <button className="link" disabled={!page} onClick={() => setPage(page - 1)}>
              Prev
            </button>
            {page + 1} / {total}
            <button className="link" disabled={page >= total - 1} onClick={() => setPage(page + 1)}>
              Next
            </button>
          </>
        )}
      </div>
      {sel && (
        <p>
          {metric === 'Failure rate' ? 'Failure rate' : 'Median'} {display(sel.median)} · range{' '}
          {display(sel.min)} – {display(sel.max)} · {sel.n}{' '}
          {paired
            ? `pairs · ${sel.incompletePairs} incomplete · ${sel.failedPairs} failed`
            : `values · ${sel.failed} diverged`}
        </p>
      )}
      {sel && <TraceComparison key={chosen} runs={runs} />}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Run</th>
              {keys.map((k) => (
                <th key={k}>{registry[k].title}</th>
              ))}
              <th>Validation</th>
              <th>Accuracy</th>
              <th>Backend</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {runs.slice(page * 50, page * 50 + 50).map((r) => (
              <tr key={r.id}>
                <td>#{r.id}</td>
                {keys.map((k) => (
                  <td key={k}>{label(r.c[k])}</td>
                ))}
                <td>{fmt(r.rows.at(-1)?.val)}</td>
                <td>{r.rows.at(-1)?.acc != null ? fmt(r.rows.at(-1)!.acc! * 100, 1) + '%' : '—'}</td>
                <td>{r.path || '—'}</td>
                <td title={r.error}>
                  {r.done ? status(r) : active.includes(r.id) ? 'Running' : status(r)}
                </td>
                <td>
                  <button
                    className="link"
                    disabled={!r.done || !!r.error || busy || r.legacy}
                    onClick={() => inspect(r)}
                  >
                    {r.states.at(-1)?.t === r.c.steps ? 'Open' : 'Replay'} <ArrowRight />
                  </button>
                  <button
                    className="icon trial-setup"
                    title={'Setup for trial ' + r.id}
                    disabled={r.legacy}
                    onClick={() => setup(r)}
                  >
                    <Sigma />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
interface Props {
  visible: boolean
  savedCount: number
  restore: () => void
  draft: Config
  group: Run[]
  busy: boolean
  paused: boolean
  running: boolean
  active: number[]
  start: (c: Config[], reuse: boolean) => void
  inspect: (r: Run) => void
  setup: (r: Run) => void
  pause: () => void
  cancel: () => void
  rev: number
}
export function Sweeps({
  visible,
  savedCount,
  restore,
  draft,
  group,
  running,
  busy,
  paused,
  active,
  start,
  inspect,
  setup,
  pause,
  cancel,
  rev,
}: Props) {
  const [preset, setPreset] = useState('Quick'),
    [custom, setCustom] = useState(axesText(mini)),
    [reuse, setReuse] = useState(true),
    [ref, setRef] = useState(study),
    [json, setJson] = useState(''),
    [showCode, toggle] = useState(false),
    [err, error] = useState('')

  const inputs = useMemo(() => {
    try {
      const axes = parsed(custom)
      const rows = expand(ref, axes)
      let peak = 0,
        layerSteps = 0
      const cache = new Map<string, number>()
      for (const c of rows) {
        const key = JSON.stringify([
          c.width,
          c.depth,
          c.size,
          c.model,
          c.precision,
          c.probe,
          c.iters,
          c.probeFormat,
          c.steps,
          c.loss,
          c.optimizer,
        ])
        if (!cache.has(key)) {
          const g = validate({ ...c, record: 'Replay' })
          cache.set(key, g.layers)
          peak = Math.max(peak, g.bytes + g.probeBytes)
        }
        layerSteps += c.steps * (cache.get(key)! + 12)
      }
      if (layerSteps > 25e6) throw Error('This history is too large. Reduce steps or split the sweep.')
      return { rows, peak }
    } catch (e) {
      return { error: (e as Error).message, rows: [], peak: 0 }
    }
  }, [custom, ref])
  if (!visible) return null
  function applyPreset(name: string) {
    setPreset(name)
    if (name === 'Custom') {
      setRef(draft)
      return
    }
    setRef(name === 'Precision' ? { ...study, backend: 'WASM' } : study)
    setCustom(
      axesText(
        name === 'Quick' ? mini : name === 'Pilot' ? pilot : name === 'Precision' ? roundingStudy : full,
      ),
    )
  }
  const current = group.length ? group : inputs.rows.map((c, i) => makeEmpty(i + 1, c))
  const completed = group.filter((r) => r.done).length,
    diverged = group.filter((r) => r.divergent).length,
    errors = group.filter((r) => r.error).length
  const total = current.length
  function begin() {
    if (inputs.rows.length) {
      start(inputs.rows, reuse)
    }
  }
  function load() {
    try {
      const { config: input, axes } = JSON.parse(json)
      const config = checked(input)
      validate(config)
      const list = expand(config, axes)
      if (!list.length) throw Error('No runs')
      setCustom(axesText(axes))
      setRef(config)
      setPreset('Custom')
      toggle(false)
    } catch (e) {
      error((e as Error).message)
    }
  }
  return (
    <>
      <aside className="sidebar sweep-side">
        <div className="config-title">
          <h2>Sweep design</h2>
          <span className="spacer" />
          <button
            title="Sweep JSON"
            className="icon"
            onClick={() => {
              setJson(JSON.stringify({ config: ref, axes: parsed(custom) }, null, 2))
              error('')
              toggle(true)
            }}
            disabled={!!inputs.error}
          >
            <Braces />
          </button>
        </div>
        <div className="config-scroll">
          <section>
            {savedCount > 0 && !group.length && (
              <button className="secondary" disabled={busy} onClick={restore}>
                <Save /> Restore {savedCount} saved runs
              </button>
            )}
            <div className="choice">
              {presets.map((p) => (
                <button key={p} onClick={() => applyPreset(p)} className={preset === p ? 'chosen' : ''}>
                  {p}
                </button>
              ))}
            </div>
            <p>
              {preset === 'Precision'
                ? 'Matched WASM runs isolate the effect of BF16, stochastic rounding and FP32 master weights for BF16 and FP8.'
                : preset === 'Quick'
                  ? 'A short learning-rate sweep on two moons.'
                  : preset === 'Pilot'
                    ? 'Endpoints of the full study across all three datasets.'
                    : preset === 'Full'
                      ? 'Matched FP32 and BF16 study. Can take hours with full curvature probes.'
                      : 'Axis values override the base settings shown here.'}
            </p>
            <button
              className={'secondary study-profile ' + (preset === 'Precision' ? 'highlight' : '')}
              onClick={() => applyPreset('Precision')}
            >
              Compare precision · 40 trials
            </button>
            <div className="summary-line">
              {ref.backend} · {ref.model} · {ref.optimizer} · {ref.steps} steps · {ref.batch} batch
            </div>
            {preset === 'Custom' && (
              <button className="link" onClick={() => setRef(draft)}>
                <RefreshCw />
                Update from Playground
              </button>
            )}
          </section>
          <section>
            <div className="section-title">
              Sweep axes
              <Hint text="Enter comma-separated values. Axis values override the base experiment." />
            </div>
            {Object.entries(custom).map(([k, v]) => (
              <label key={k} className="fieldbox">
                <span>{registry[k as Field].title}</span>
                <div className="axis-input">
                  <input
                    value={v}
                    onChange={(e) => {
                      setCustom({ ...custom, [k]: e.target.value })
                      setPreset('Custom')
                    }}
                    aria-label={'Sweep ' + k}
                  />
                  <button
                    className="icon"
                    title={'Remove ' + k}
                    onClick={() => {
                      const x = { ...custom }
                      delete x[k]
                      setCustom(x)
                      setPreset('Custom')
                    }}
                  >
                    <X />
                  </button>
                </div>
              </label>
            ))}
            <select
              aria-label="Add sweep axis"
              value=""
              onChange={(e) => {
                const k = e.target.value as Field
                setCustom({ ...custom, [k]: String(ref[k]) })
                setPreset('Custom')
              }}
            >
              <option value="" disabled>
                + Add axis
              </option>
              {(Object.keys(registry) as Field[])
                .filter((k) => !Object.hasOwn(custom, k) && !['record', 'backend'].includes(k))
                .map((k) => (
                  <option key={k} value={k}>
                    {registry[k].title}
                  </option>
                ))}
            </select>
          </section>
          <section>
            <label className="checkbox">
              <input type="checkbox" checked={reuse} onChange={(e) => setReuse(e.target.checked)} />
              Reuse completed runs
            </label>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={ref.probe > 0}
                onChange={() => setRef({ ...ref, probe: ref.probe ? 0 : 50 })}
              />
              Estimate curvature
            </label>
            <div className="dim">
              {inputs.error ? (
                <span className="error">{inputs.error}</span>
              ) : (
                `${bytes(inputs.peak)} estimated peak per CPU graph. Initial and final states are saved when they fit within 64 MB across the sweep. Larger sweeps keep measurements only.`
              )}
            </div>
          </section>
        </div>
        {group.length > 0 && !busy && group.some((r) => !r.done || r.error || r.legacy) && (
          <button
            className="continue"
            onClick={() =>
              start(
                group.map((r) => r.c),
                true,
              )
            }
          >
            Continue previous sweep <ArrowRight />
          </button>
        )}
        <div id="sweep-action" className="sidebar-foot">
          <Primary
            busy={running}
            paused={paused}
            start={begin}
            pause={pause}
            cancel={cancel}
            label={`Run ${compact(inputs.rows.length)} trials`}
            disabled={busy || !!inputs.error}
          />
        </div>
      </aside>
      <main className="page sweeps">
        <div className="page-head">
          <div>
            <h1>{group.length ? 'Sweep results' : 'Sweep preview'}</h1>
            <p>
              {group.length
                ? `${completed} / ${total} complete · ${diverged} diverged · ${errors} errors`
                : `${total} configurations · cells fill as runs finish`}
            </p>
          </div>
          {group.length > 0 && (
            <button className="secondary" onClick={() => download('sweep.csv', summaryCSV(group))}>
              <Download /> Export CSV
            </button>
          )}
        </div>
        {total > 0 && (
          <>
            <div className="progress">
              <i style={{ width: (100 * completed) / total + '%' }} />
            </div>
            <Results
              key={(group.length ? 'loaded' : 'preview') + total + Object.keys(custom).join()}
              group={current}
              active={active}
              inspect={inspect}
              setup={setup}
              rev={rev}
              busy={busy}
            />
          </>
        )}
      </main>
      {showCode && (
        <Modal name="Sweep JSON" close={() => toggle(false)} wide>
          <div className="dialog-body">
            <textarea
              aria-label="Sweep JSON"
              className="editor big"
              value={json}
              onChange={(e) => setJson(e.target.value)}
            />
            <span className="error">{err}</span>
          </div>
          <div className="dialog-footer">
            <button onClick={() => download('sweep.json', json)}>
              <Download />
              Download
            </button>
            <button className="primary" onClick={load}>
              Apply
            </button>
          </div>
        </Modal>
      )}
    </>
  )
}
function makeEmpty(id: number, c: Config): Run {
  return { id, c, rows: [], states: [], path: '', ms: 0, done: false, divergent: false }
}
