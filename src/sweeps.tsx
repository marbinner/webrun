import { useMemo, useRef, useState } from 'react'
import {
  Sigma,
  ArrowDown,
  ArrowUp,
  ArrowRight,
  Download,
  X,
  Braces,
  Save,
  RefreshCw,
} from 'lucide-react'
import {
  type Config,
  type Field,
  registry,
  expand,
  mini,
  roundingStudy,
  full,
  pilot,
  study,
  checked,
} from './config'
import { download, summaryCSV } from './export'
import type { Experiment } from './experiments'
import { fmt, compact, bytes } from './format'
import { validate } from './graph'
import { Pick, Hint, Plot, getSeries, palette } from './plots'
import { type Run, status, makeRun, rankings, rankRuns } from './run'
import { axesText, parsed, scores, summarize, estimateSweep } from './sweep'
import { Primary, Modal } from './ui'

const presets = ['Quick', 'Pilot', 'Full', 'Custom']
function TraceComparison({ runs }: { runs: Run[] }) {
  const [hover, move] = useState<number>(),
    [selected, step] = useState<number>()
  const [metric, set] = useState('Validation loss')
  const rows = runs.filter((r) => r.done && r.rows.length && !r.error)
  const max = Math.max(...rows.map((r) => r.c.steps))
  const key =
    metric === 'Validation loss'
      ? 'val'
      : metric === 'Training loss'
        ? 'loss'
        : metric === 'Gradient norm'
          ? 'grad'
          : 'lambda'
  const series = useMemo(
    () => rows.slice(0, 6).map((r, i) => getSeries(r.rows, key, '#' + r.id, palette[i])),
    [runs, rows.length, key],
  )
  if (!rows.length) return null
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
  experiment,
  active,
  inspect,
  setup,
  busy,
  rev,
}: {
  group: Run[]
  experiment?: Experiment
  active: number[]
  inspect: (r: Run) => void
  setup: (r: Run) => void
  busy: boolean
  rev: number
}) {
  const [xAxis, yAxis] = Object.keys(experiment?.axes ?? {}) as Field[]
  const [metric, setMetric] = useState<string>(experiment?.score ?? scores[0]),
    [h, setH] = useState<Field>(xAxis ?? 'lr'),
    [v, setV] = useState<Field>(
      () => yAxis ?? (new Set(group.map((r) => r.c.precision)).size > 2 ? 'precision' : 'width'),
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
  const sets = x === 'dataset' || y === 'dataset' ? ['All datasets'] : options.dataset
  // Runs are updated in place. Cell membership depends on configs and
  // filters, whereas score summaries also depend on training progress.
  const { cells, all, facets } = useMemo(() => {
    const facets = keys.filter(
      (k) => k !== x && k !== y && k !== 'dataset' && !(paired && k === 'precision'),
    )
    const cells = new Map<string, Run[]>()
    const all: Run[] = []
    for (const r of group) {
      if (paired && !['FP32', target].includes(r.c.precision)) continue
      if (!facets.every((k) => !filters[k] || filters[k] === 'All' || String(r.c[k]) === filters[k]))
        continue
      const key = [sets.length === 1 ? sets[0] : r.c.dataset, r.c[x], r.c[y]].join('|')
      if (!cells.has(key)) cells.set(key, [])
      cells.get(key)!.push(r)
      all.push(r)
    }
    return { cells, all, facets }
  }, [keys, group, filters, x, y, paired, target, sets[0], sets.length])
  const summaries = useMemo(
    () => new Map([...cells].map(([k, rs]) => [k, summarize(rs, metric, target)])),
    [cells, rev, metric, target],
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
  const describe = (ds: string | number, a: string, b: string) =>
    [ds, registry[x].title + ' ' + a, registry[y].title + ' ' + b].join(' · ')
  const chosen = selected && cells.has(selected) ? selected : ''
  const [dataset, column, row] = chosen.split('|')
  const [order, sort] = useState('Trial order')
  const matches = cells.get(chosen) ?? all
  const runs = useMemo(() => rankRuns(matches, order), [matches, order, rev])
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
        {axis(x, setH, y, 'Columns')}
        {axis(y, setV, x, 'Rows')}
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
              {available.length ? (
                <>
                  <span>{display(lo)}</span>
                  <i className="heat-scale" />
                  <span>{display(hi)}</span>
                </>
              ) : (
                <small>Trials per setting</small>
              )}
            </div>
            <div className="heat-scroll">
              <div
                className="heatmap"
                style={{
                  gridTemplateColumns: `minmax(var(--row-min),auto) repeat(${options[x].length},minmax(max-content,1fr))`,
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
                      count = cells.get(key)?.length ?? 0,
                      m = summaries.get(key)
                    const level = m?.median == null ? 0 : 0.15 + (0.8 * (m.median - lo)) / (hi - lo || 1)
                    const color = level ? `color-mix(in srgb,#a888ff ${level * 100}%,#21212c)` : ''
                    return (
                      <button
                        key={key}
                        disabled={!m}
                        className={chosen === key ? 'chosen' : ''}
                        aria-pressed={chosen === key}
                        aria-label={[
                          describe(ds, label(a), label(b)),
                          count + (count === 1 ? ' trial' : ' trials'),
                          metric + ' ' + display(m?.median),
                        ].join(' · ')}
                        title={
                          m ? `${m.done} completed · ${m.failed} diverged · ${m.n} values` : 'Excluded'
                        }
                        style={{ background: color, color: level > 0.58 ? '#100d19' : undefined }}
                        onClick={() => {
                          setCell(chosen === key ? '' : key)
                          setPage(0)
                        }}
                      >
                        {m?.median == null && m?.failed ? (
                          'Failed'
                        ) : m && !m.done ? (
                          <span className="trial-count">
                            {count} {count === 1 ? 'trial' : 'trials'}
                          </span>
                        ) : (
                          display(m?.median)
                        )}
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
        <h3>{chosen ? describe(dataset, column, row) : 'All matching runs'}</h3>
        <span className="dim">
          {runs.length} {runs.length === 1 ? 'run' : 'runs'}
        </span>
        {chosen && (
          <button className="link" onClick={() => setCell('')}>
            Clear selection <X />
          </button>
        )}
        <div className="spacer" />
        <Pick
          label="Sort trials"
          value={order}
          options={['Trial order', ...rankings]}
          set={(v) => {
            sort(v)
            setPage(0)
          }}
        />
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
              <th>Validation loss</th>
              <th>Accuracy</th>
              <th>Backend</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {runs.slice(page * 50, page * 50 + 50).map((r) => {
              const state = !r.done && active.includes(r.id) ? 'Running' : status(r)
              return (
                <tr key={r.id}>
                  <td>#{r.id}</td>
                  {keys.map((k) => (
                    <td key={k}>{label(r.c[k])}</td>
                  ))}
                  <td>{fmt(r.rows.at(-1)?.val)}</td>
                  <td>{r.rows.at(-1)?.acc != null ? fmt(r.rows.at(-1)!.acc! * 100, 1) + '%' : '—'}</td>
                  <td>{r.path || '—'}</td>
                  <td title={r.error} data-status={state}>
                    {state}
                  </td>
                  <td>
                    <button
                      className="link"
                      disabled={!r.done || !!r.error || busy || r.legacy}
                      onClick={() => inspect(r)}
                    >
                      {r.c.timing !== 'Monitor' && r.states.at(-1)?.t === r.c.steps ? 'Open' : 'Replay'}{' '}
                      <ArrowRight />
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
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
interface Props {
  visible: boolean
  initial?: Experiment
  savedCount: number
  restore: () => void
  draft: Config
  group: Run[]
  busy: boolean
  paused: boolean
  running: boolean
  active: number[]
  start: (c: Config[], reuse: boolean, keep?: boolean) => void
  inspect: (r: Run) => void
  setup: (r: Run) => void
  pause: () => void
  cancel: () => void
  rev: number
}
export function Sweeps({
  visible,
  initial,
  savedCount,
  restore,
  draft,
  group: previous,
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
  const designPane = useRef<HTMLElement>(null),
    resultsPane = useRef<HTMLElement>(null)
  const [preset, setPreset] = useState(initial?.title ?? 'Quick'),
    [custom, setCustom] = useState(() => axesText(initial?.axes ?? mini)),
    [reuse, setReuse] = useState(true),
    [ref, setRef] = useState(initial?.config ?? study),
    [json, setJson] = useState(''),
    [showCode, toggle] = useState(false),
    [err, error] = useState('')

  // Opening a preset only changes the draft. Keep the last results available
  // for inspection and reuse until the user explicitly starts another sweep.
  const [preview, setPreview] = useState(!!initial)
  const [submitted, setSubmitted] = useState<Experiment>()
  const experiment = initial?.title === preset ? initial : undefined
  const group = preview ? [] : previous
  const inputs = useMemo(() => {
    try {
      const axes = parsed(custom)
      const rows = expand(ref, axes)
      const { peak, keep } = estimateSweep(rows)
      return { rows, peak, keep }
    } catch (e) {
      return { error: (e as Error).message, rows: [], peak: 0 }
    }
  }, [custom, ref])
  const current = useMemo(
    () => (!preview && previous.length ? previous : inputs.rows.map((c, i) => makeRun(i + 1, c))),
    [previous, preview, inputs],
  )
  if (!visible) return null
  function applyPreset(name: string) {
    if (!busy) setPreview(true)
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
  let completed = 0,
    diverged = 0,
    errors = 0
  for (const r of group) {
    if (r.done) completed++
    if (r.divergent) diverged++
    if (r.error) errors++
  }
  const total = current.length
  function begin() {
    if (inputs.rows.length) {
      setSubmitted(experiment)
      setPreview(false)
      start(inputs.rows, reuse, inputs.keep)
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
      if (!busy) setPreview(true)
      setPreset('Custom')
      toggle(false)
    } catch (e) {
      error((e as Error).message)
    }
  }
  return (
    <>
      <aside className="sidebar sweep-side" ref={designPane}>
        <div className="config-title">
          <h2>Sweep design</h2>
          <span className="spacer" />
          <button className="link sweep-jump" onClick={() => resultsPane.current?.scrollIntoView()}>
            {group.length ? 'Results' : 'Preview'} <ArrowDown />
          </button>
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
            {previous.length > 0 && !busy && (
              <button className="link" onClick={() => setPreview(!preview)}>
                {preview ? 'Show last sweep' : 'Preview current design'} <ArrowRight />
              </button>
            )}
            {savedCount > 0 && !previous.length && (
              <button
                className="secondary"
                disabled={busy}
                onClick={() => {
                  setPreview(false)
                  restore()
                }}
              >
                <Save /> Restore {savedCount} saved runs
              </button>
            )}
            <div className="choice">
              {presets.map((p) => (
                <button
                  key={p}
                  onClick={() => applyPreset(p)}
                  aria-pressed={preset === p}
                  className={preset === p ? 'chosen' : ''}
                >
                  {p}
                </button>
              ))}
            </div>
            {experiment && <h3 className="study-name">{experiment.title}</h3>}
            <p>
              {experiment
                ? experiment.question
                : preset === 'Precision'
                  ? 'Matched WASM runs isolate the effect of BF16, stochastic rounding and FP32 master weights for BF16 and FP8.'
                  : preset === 'Quick'
                    ? 'A short learning-rate sweep on two moons.'
                    : preset === 'Pilot'
                      ? 'Endpoints of the full study across all three datasets.'
                      : preset === 'Full'
                        ? 'Matched FP32 and BF16 study. Can take hours with full curvature probes.'
                        : 'Axis values override the base settings shown here.'}
            </p>
            {!experiment && (
              <button
                className={'secondary study-profile ' + (preset === 'Precision' ? 'highlight' : '')}
                onClick={() => applyPreset('Precision')}
              >
                Compare precision · 40 trials
              </button>
            )}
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
                onChange={() =>
                  setRef({ ...ref, probe: ref.probe ? 0 : (experiment?.config.probe ?? 50) })
                }
              />
              Estimate curvature
            </label>
            <div className="dim">
              {inputs.error ? (
                <span className="error">{inputs.error}</span>
              ) : (
                <>
                  {bytes(inputs.peak)} peak per CPU graph (estimated).{' '}
                  {inputs.keep
                    ? 'Initial and final states fit the 64 MB sweep budget.'
                    : 'Checkpoints exceed 64 MB. Replay a trial to inspect its tensors.'}
                </>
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
      <main className="page sweeps" ref={resultsPane}>
        <div className="page-head">
          <div>
            <h1>{group.length ? 'Sweep results' : 'Sweep preview'}</h1>
            <button className="link sweep-jump" onClick={() => designPane.current?.scrollIntoView()}>
              Design <ArrowUp />
            </button>
            <p>
              {group.length
                ? `${completed} / ${total} complete · ${diverged} diverged · ${errors} errors`
                : `${total} configurations · select a cell to see its trials`}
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
            {group.length > 0 && (
              <div
                className="progress"
                role="progressbar"
                aria-label="Completed trials"
                aria-valuenow={completed}
                aria-valuemax={total}
              >
                <i style={{ width: (100 * completed) / total + '%' }} />
              </div>
            )}
            <Results
              key={(group.length ? 'loaded' : 'preview') + total + Object.keys(custom).join()}
              group={current}
              experiment={group.length ? submitted : experiment}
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
