import { useState } from 'react'
import { Check, Plus, Download, Trash2 } from 'lucide-react'
import { type Config, type Field, checked, precisionInfo } from './config'
import { download } from './export'
import { compact, bytes } from './format'
import { validate, graphOperations } from './graph'
import { imageShape, validationSize } from './images'
import { Hint } from './plots'
import { Modal, type Change, Numeric, FieldBox } from './ui'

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
  const image = imageShape(c)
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
      graph: [...parts, id + ' = ' + expr, 'out = dense(' + id + (image ? ', 10)' : ', 1)')].join('\n'),
    })
    setA(id)
  }
  return (
    <Modal name={code ? 'Experiment JSON' : 'Experiment settings'} close={close} wide>
      {!code && (
        <div className="setting-tabs">
          {sections.map((name) => (
            <button
              key={name}
              aria-pressed={tab === name}
              className={tab === name ? 'selected' : ''}
              onClick={() => show(name)}
            >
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
                {group(['dataset', 'size', image ? 'resolution' : 'noise', 'dataSeed', 'init', 'scale'])}
                {image ? (
                  <p>
                    {image.original} × {image.original} {image.channels === 3 ? 'RGB' : 'grayscale'} →{' '}
                    {image.side} × {image.side} inputs.{' '}
                    {image.pool > 1 ? image.pool + ' × ' + image.pool + ' average pooling. ' : ''}
                    Standardized per channel with training statistics. {c.size} training examples and{' '}
                    {validationSize(c)} disjoint validation examples drawn by data seed from the original
                    training split. Labels cycle through all ten classes. The official test set stays
                    untouched.
                  </p>
                ) : (
                  <p>
                    Training and validation use independent samples. The data seed keeps them fixed when
                    the training seed changes.
                  </p>
                )}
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
                {group(['record', 'valid', 'probe', 'probeSize', 'iters', 'timing'])}
                <p>
                  Monitor the first 10% loss rise from initialization using past updates. Requires fixed
                  full-batch SGD without momentum or decay, FP32 or FP64, and a constant rate on WASM.
                </p>
                <p>
                  Use 0 for full probe samples or 0 for Hessian frequency to disable it. Full stores
                  every parameter and optimizer state up to 256 MB. Auto can use periodic checkpoints.
                  Inspected tensors are recomputed from the nearest state.
                </p>
                <p>
                  For binary GPU training, FP32 curvature probes use WebGPU when they fit the memory
                  budget. Image classifiers and FP64 probes use WASM.
                </p>
              </>
            )}
            {tab === 'Graph builder' && (
              <>
                <h4>
                  Graph builder{' '}
                  <Hint
                    text={image ? 'Use ten output logits, one per class.' : 'Use one output logit.'}
                  />
                </h4>
                {group(
                  c.model === 'Custom' || c.model === 'Linear'
                    ? ['model']
                    : c.model === 'Deep linear'
                      ? ['model', 'width', 'depth']
                      : ['model', 'activation', 'width', 'depth'],
                )}
                <h4>Custom graph</h4>
                {c.model !== 'Custom' && (
                  <p>Adding an operation or editing this code switches the draft to Custom.</p>
                )}
                <div className="builder">
                  <select aria-label="Operation" value={op} onChange={(e) => setOp(e.target.value)}>
                    {graphOperations.map((x) => (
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
                  Each line names a tensor. Combine earlier tensors with add or mul to make branches.
                  Finish with out = dense(source, {image ? 10 : 1}).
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
