import { useState, useEffect, useRef, type ReactNode } from 'react'
import {
  Activity,
  Braces,
  ChevronDown,
  Database,
  Settings2,
  Network,
  RotateCcw,
  Play,
  Pause,
  Square,
  X,
  Check,
  Plus,
  SlidersHorizontal,
  Download,
  GitFork,
  Trash2,
} from 'lucide-react'
import {
  type Config,
  base,
  registry,
  type Field,
  checked,
  datasets,
  acts,
  compact,
  precisionInfo,
} from './config'
import { compile, customUpdate } from './graph'
import { Mini, Hint } from './plots'

export function download(name: string, content: string | Blob) {
  const a = document.createElement('a'),
    url = URL.createObjectURL(
      content instanceof Blob ? content : new Blob([content], { type: 'text/plain' }),
    )
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
export function Modal({
  name,
  close,
  children,
  wide = false,
}: {
  name: string
  close: () => void
  children: ReactNode
  wide?: boolean
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = dialog.current!
    el.showModal()
    return () => el.close()
  }, [])
  return (
    <dialog
      className={wide ? 'wide' : ''}
      ref={dialog}
      onCancel={close}
      aria-label={name}
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <div className="dialog-inner">
        <div className="dialog-head">
          <h2>{name}</h2>
          <button className="icon" title="Close" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  )
}
export type Change = (c: Config) => void
export function FieldBox({
  c,
  change,
  k,
  title,
}: {
  c: Config
  change: Change
  k: Field
  title?: string
}) {
  const r = registry[k],
    label = title ?? r.title
  const update = (v: string | number) => {
    const next = { ...c, [k]: v }
    if (k === 'optimizer') {
      next.momentum = v === 'SGD' ? 0 : 0.9
      next.lr = v === 'SGD' ? 0.1 : 0.01
    }
    if (k === 'size') {
      next.batch = Math.min(next.batch, next.size)
      next.probeSize = Math.min(next.probeSize, next.size)
    }
    if (k === 'precision' && v === 'FP64') {
      next.actFormat = 'FP32'
      next.gradFormat = 'FP32'
    }
    change(next)
  }
  return (
    <label className="fieldbox">
      <span>{label}</span>
      {'options' in r ? (
        <div className="selectbox">
          <select value={c[k]} aria-label={label} onChange={(e) => update(e.target.value)}>
            {r.options.map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
          <ChevronDown size={14} />
        </div>
      ) : (
        <Numeric
          value={+c[k]}
          min={r.min}
          max={r.max}
          step={'int' in r ? 1 : 'any'}
          label={label}
          set={update}
        />
      )}
    </label>
  )
}
export function Numeric({
  value,
  min,
  max,
  step,
  label,
  set,
}: {
  value: number
  min: number
  max: number
  step: number | string
  label: string
  set: (v: number) => void
}) {
  const [s, edit] = useState(String(value))
  useEffect(() => {
    if (+s !== value) edit(String(value))
  }, [value])
  return (
    <input
      aria-label={label}
      type="number"
      value={s}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        edit(e.target.value)
        if (e.target.value !== '') set(+e.target.value)
      }}
      onBlur={() => edit(String(value))}
    />
  )
}
export function validate(c: Config) {
  c = checked(c)
  const g = compile(c)
  if (c.optimizer === 'Custom') customUpdate(c.update)
  return g
}
export const bytes = (v: number) =>
  v < 1e6
    ? Math.ceil(v / 1000) + ' KB'
    : v > 1e9
      ? (v / 1e9).toFixed(1) + ' GB'
      : (v / 1e6).toFixed(1) + ' MB'
const sections = ['Data', 'Learning', 'Graph builder', 'Precision', 'Recording']
export function Advanced({
  section,
  initial,
  save,
  close,
  code = false,
}: {
  section: string
  initial: Config
  save: Change
  close: () => void
  code?: boolean
}) {
  const [tab, show] = useState(sections.includes(section) ? section : 'Learning')
  const [c, set] = useState(initial)
  const [json, edit] = useState(JSON.stringify(c, null, 2))
  const [error, setError] = useState('')
  const [a, setA] = useState('x'),
    [b, setB] = useState('x'),
    [op, setOp] = useState('dense'),
    [width, setWidth] = useState(32)
  const refs = [
    'x',
    ...c.graph
      .split('\n')
      .map((l) => l.split('=')[0].trim())
      .filter((name) => name && name !== 'out'),
  ]
  const group = (keys: Field[]) => (
    <div className="formgrid">
      {keys.map((k) => (
        <FieldBox key={k} c={c} change={set} k={k} />
      ))}
    </div>
  )
  let estimate = ''
  try {
    const g = validate(code ? JSON.parse(json) : c)
    estimate = `${compact(g.count)} parameters · ${bytes(g.bytes)} CPU graph · ${bytes(g.traceBytes)} full state history`
  } catch (e) {
    estimate = (e as Error).message
  }
  const apply = () => {
    try {
      const v = code ? JSON.parse(json) : c
      validate(v)
      save(checked(v))
      close()
    } catch (e) {
      setError((e as Error).message)
    }
  }
  function insert() {
    const parts = c.graph.split('\n').filter((l) => l && !l.trim().startsWith('out'))
    const id = 'node' + refs.length
    const expr =
      op + '(' + a + (op === 'dense' ? ', ' + width : op === 'add' || op === 'mul' ? ', ' + b : '') + ')'
    set({
      ...c,
      model: 'Custom',
      graph: [...parts, id + ' = ' + expr, 'out = dense(' + id + ', 1)'].join('\n'),
    })
    setA(id)
  }
  return (
    <Modal name={code ? 'Experiment JSON' : 'Experiment settings'} close={close} wide>
      {!code && (
        <div className="setting-tabs">
          {sections.map((name) => (
            <button key={name} className={tab === name ? 'selected' : ''} onClick={() => show(name)}>
              {name}
            </button>
          ))}
        </div>
      )}
      <div className="dialog-body" key={tab}>
        {code ? (
          <>
            <p>
              Edit or paste a configuration. Applying it updates the controls without launching training.
            </p>
            <textarea
              className="editor big"
              spellCheck={false}
              value={json}
              onChange={(e) => edit(e.target.value)}
            />
          </>
        ) : (
          <>
            {tab === 'Data' && (
              <>
                <h4>Data & initialization</h4>
                {group(['dataset', 'size', 'noise', 'dataSeed', 'init', 'scale'])}
                <p>
                  Training and validation have the same sample count and independent splits. The data
                  seed keeps them fixed when the training seed changes.
                </p>
              </>
            )}
            {tab === 'Learning' && (
              <>
                <h4>Learning</h4>
                {group(['loss', 'schedule', 'decay', 'optimizer', 'lr', 'momentum'])}
                {c.loss === 'Custom' && (
                  <label className="fieldbox">
                    Per-example loss, averaged over the batch
                    <input
                      value={c.objective}
                      onChange={(e) => set({ ...c, objective: e.target.value })}
                    />
                    <small>
                      Use out for logits and y for labels. Supports elementwise graph functions below.
                    </small>
                  </label>
                )}
                {c.optimizer === 'Custom' && (
                  <label className="fieldbox">
                    Update subtracted from each weight
                    <input value={c.update} onChange={(e) => set({ ...c, update: e.target.value })} />
                    <small>
                      Use + − * / and parentheses with lr, w, g, beta, m (previous momentum), decay and
                      t. Momentum follows m = beta * m + g.
                    </small>
                  </label>
                )}
                {group(['batch', 'steps', 'seed'])}
                <p>
                  Momentum sets the SGD velocity coefficient, the AdamW first moment or the RMSProp
                  moving average. AdaGrad ignores it.
                </p>
              </>
            )}
            {tab === 'Precision' && (
              <>
                <h4>Precision & execution</h4>
                {group([
                  'backend',
                  'precision',
                  'probeFormat',
                  ...(c.precision === 'FP64' ? [] : (['actFormat', 'gradFormat'] as Field[])),
                ])}
                <div className="precision-summary">
                  <b>{c.precision}</b>
                  <p>{precisionInfo(c.precision)}</p>
                </div>
                <p>
                  Auto benchmarks eligible GPU jobs and runs unsupported graphs in WASM. Set the device
                  explicitly for comparisons.
                </p>
                <p>
                  FP64 runs on the CPU. Other profiles use FP32 arithmetic. Low precision simulates
                  rounding on parameter storage, after activation or during backpropagation. INT8 uses a
                  fixed ±1 range. FP8 saturates at the format limit. Probes use the smooth objective.
                </p>
              </>
            )}
            {tab === 'Recording' && (
              <>
                <h4>History & measurements</h4>
                {group(['record', 'valid', 'probe', 'probeSize', 'iters'])}
                <p>
                  Use 0 for full probe samples or 0 for Hessian frequency to disable it. Full stores
                  every parameter and optimizer state up to 256 MB. Auto can use periodic checkpoints.
                  Inspected tensors are recomputed from the nearest state.
                </p>
                <p>
                  For GPU training, FP32 curvature probes use WebGPU when they fit the memory budget.
                  Select FP64 probe arithmetic for a WASM reference.
                </p>
              </>
            )}
            {tab === 'Graph builder' && (
              <>
                <h4>
                  Graph builder{' '}
                  <Hint text="Append operations to the model. The output is a single logit." />
                </h4>
                {group(['model', 'activation', 'width', 'depth'])}
                <div className="builder">
                  <select aria-label="Operation" value={op} onChange={(e) => setOp(e.target.value)}>
                    {[
                      'dense',
                      ...acts.map((s) => s.toLowerCase()),
                      'add',
                      'mul',
                      'norm',
                      'softmax',
                      'square',
                      'neg',
                      'exp',
                      'log',
                    ].map((x) => (
                      <option key={x}>{x}</option>
                    ))}
                  </select>
                  <select aria-label="Source" value={a} onChange={(e) => setA(e.target.value)}>
                    {refs.map((x, i) => (
                      <option key={i}>{x}</option>
                    ))}
                  </select>
                  {op === 'dense' && (
                    <Numeric
                      label="New width"
                      min={1}
                      max={4096}
                      step={1}
                      value={width}
                      set={setWidth}
                    />
                  )}
                  {(op === 'add' || op === 'mul') && (
                    <select aria-label="Second source" value={b} onChange={(e) => setB(e.target.value)}>
                      {refs.map((x, i) => (
                        <option key={i}>{x}</option>
                      ))}
                    </select>
                  )}
                  <button onClick={insert}>
                    <Plus /> Add
                  </button>
                  <button
                    className="icon"
                    title="Clear graph"
                    onClick={() => {
                      set({ ...c, graph: '' })
                      setA('x')
                      setB('x')
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
                <textarea
                  className="editor"
                  spellCheck={false}
                  aria-label="Model graph"
                  value={c.graph}
                  onChange={(e) => {
                    set({ ...c, model: 'Custom', graph: e.target.value })
                    setA('x')
                    setB('x')
                  }}
                />
                <p>
                  Choose Custom or edit this program. Each line names a tensor. Combine earlier tensors
                  with add or mul to make branches. Finish with out = dense(source, 1).
                </p>
              </>
            )}
          </>
        )}
      </div>
      <div className="dialog-footer">
        <div className={error ? 'error' : 'dim'}>{error || estimate}</div>
        {code && (
          <button title="Download configuration" onClick={() => download('webrun.json', json)}>
            <Download />
          </button>
        )}
        <button className="primary" onClick={apply}>
          <Check /> Apply
        </button>
      </div>
    </Modal>
  )
}
export function Primary({
  busy,
  paused,
  start,
  pause,
  cancel,
  label,
  disabled = false,
}: {
  busy: boolean
  paused: boolean
  start: () => void
  pause: () => void
  cancel: () => void
  label: string
  disabled?: boolean
}) {
  return (
    <div className="primary-group">
      {busy ? (
        <>
          <button className="primary" onClick={pause}>
            {paused ? <Play /> : <Pause />}
            {paused ? 'Resume' : 'Pause'}
          </button>
          <button className="stop" title="Stop" onClick={cancel}>
            <Square fill="currentColor" />
          </button>
        </>
      ) : (
        <button className="primary" onClick={start} disabled={disabled}>
          <Play size={16} fill="currentColor" />
          {label}
          <kbd>{/Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'} ↵</kbd>
        </button>
      )}
    </div>
  )
}
export function Controls({
  c,
  change,
  open,
  primary,
  dirty,
}: {
  c: Config
  change: Change
  open: (m: string) => void
  primary: ReactNode
  dirty: boolean
}) {
  const f = (k: Field, title?: string) => <FieldBox k={k} c={c} change={change} title={title} />
  return (
    <aside className="sidebar">
      <div className="config-title">
        <h2>Experiment</h2>
        {dirty && <i className="dirty" title="Settings changed" />}
        <span className="spacer" />
        <button className="icon" title="Reset settings" onClick={() => change(base)}>
          <RotateCcw />
        </button>
        <button className="icon" title="Experiment JSON" onClick={() => open('json')}>
          <Braces />
        </button>
      </div>
      <div className="config-scroll">
        <section>
          <div className="section-title">
            <Database />
            Dataset
            <span className="spacer" />
            <button className="link" onClick={() => open('Data')}>
              {c.size.toLocaleString()} samples
              <ChevronDown size={13} />
            </button>
          </div>
          <div className="datasets">
            {datasets.slice(0, 3).map((name) => (
              <button
                key={name}
                className={c.dataset === name ? 'chosen' : ''}
                onClick={() => change({ ...c, dataset: name })}
              >
                <Mini name={name} />
                {name}
              </button>
            ))}
          </div>
          {datasets.indexOf(c.dataset) > 2 && f('dataset')}
        </section>
        <section>
          <div className="section-title">
            <Network />
            Network
          </div>
          <div className="two">
            {f('model', 'Model')}
            {f('activation')}
          </div>
          {c.model === 'Custom' ? (
            <button className="fullwidth" onClick={() => open('Graph builder')}>
              <Braces /> Edit graph
            </button>
          ) : (
            c.model !== 'Linear' && (
              <div className="two">
                {f('depth')}
                {f('width', 'Layer width')}
              </div>
            )
          )}
        </section>
        <section>
          <div className="section-title">
            <Activity />
            Optimization
          </div>
          <div className="two">
            {f('optimizer')}
            {f('lr')}
          </div>
          <div className="two">
            {f('batch')}
            {f('steps')}
          </div>
        </section>
        <section>
          <div className="section-title">
            <SlidersHorizontal />
            Runtime
          </div>
          <div className={'two ' + (c.precision.length > 9 ? 'wide-precision' : '')}>
            {f('precision')}
            {f('seed')}
          </div>
          {c.precision !== 'FP32' && (
            <button className="profile-info" onClick={() => open('Precision')}>
              {precisionInfo(c.precision)}
            </button>
          )}
          <button className="advanced" onClick={() => open('settings')}>
            <Settings2 />
            Advanced settings
          </button>
        </section>
      </div>
      <div className="sidebar-foot">{primary}</div>
    </aside>
  )
}
export function Fork({
  c,
  t,
  close,
  go,
}: {
  c: Config
  t: number
  close: () => void
  go: (x: Config) => void
}) {
  const [cfg, set] = useState({ ...c, steps: Math.max(c.steps, Math.min(10000, t + 100)), lr: c.lr / 2 })
  return (
    <Modal name={'Fork at step ' + t} close={close}>
      <div className="dialog-body">
        <p>
          Branch from this state with the same weights, optimizer history and random stream. Compare the
          result against the original run.
        </p>
        <div className="two">
          <FieldBox k="lr" c={cfg} change={set} />
          <FieldBox k="steps" c={cfg} title="End step" change={set} />
        </div>
      </div>
      <div className="dialog-footer">
        <button className="primary" disabled={cfg.steps <= t} onClick={() => go(cfg)}>
          <GitFork />
          Fork & train
        </button>
      </div>
    </Modal>
  )
}
