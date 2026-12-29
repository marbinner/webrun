import { memo, useState, useMemo } from 'react'
import { imageShape, validationSize } from './images'
import { Pin, PinOff, Download } from 'lucide-react'
import { Op, ops } from './abi'
import { type Config, precisionInfo, lrAt, master } from './config'
import { download } from './export'
import { validate, type Graph, type Tensor } from './graph'
import { type Run, runName, phases } from './run'
import { Modal } from './ui'
import katex from 'katex'
import 'katex/dist/katex-swap.min.css'

const tex = String.raw
const Eq = memo(function Equation({ children }: { children: string }) {
  // Only templates, validated enums, numeric values and graph IDs feed the renderer.
  const __html = katex.renderToString(children, { throwOnError: false, trust: false, strict: 'error' })
  return <div className="equation" dangerouslySetInnerHTML={{ __html }} />
})
function num(n: number) {
  const [x, e] = String(n).split('e')
  return e ? tex`${x}\cdot 10^{${Number(e)}}` : x
}
function ref(p: Tensor) {
  if (p.op === Op.INPUT) return p.id ? 'y' : 'x'
  if (p.op === Op.PARAM) return p.name === 'Position table' ? 'P' : p.name[0] + '_{' + p.layer + '}'
  return 'T_{' + p.id + '}'
}
function expression(g: Graph, p: Tensor) {
  const [a, b] = p.from.map((id) => ref(g.nodes[id]))
  const name = ref(p)
  const shape = tex`\mathbb R^{${p.rows}\times ${p.cols}}`
  if (p.op === Op.INPUT || p.op === Op.PARAM) return tex`${name}\in ${shape}`
  const forms = {
    [Op.MM]: tex`${a}\,${b}`,
    [Op.ADD]: tex`${a}+${b}`,
    [Op.MUL]: tex`${a}\odot ${b}`,
    [Op.TANH]: tex`\tanh(${a})`,
    [Op.RELU]: tex`\max(0,${a})`,
    [Op.SIGMOID]: tex`\sigma(${a})`,
    [Op.SILU]: tex`${a}\odot\sigma(${a})`,
    [Op.SIN]: tex`\sin(${a})`,
    [Op.ID]: tex`\operatorname{reshape}_{${p.rows}\times ${p.cols}}(${a})`,
    [Op.NORM]: tex`\operatorname{LN}_{10^{-5}}(${a})`,
    [Op.SOFTMAX]: tex`\operatorname{softmax}(${a})`,
    [Op.SCORES]: tex`${a}\,${b}^{\top}/\sqrt{${g.nodes[p.from[0]]?.cols}}`,
    [Op.MIX]: tex`${a}\,${b}`,
    [Op.POOL]:
      p.name === 'Class mean'
        ? tex`\operatorname{mean}_{\text{classes}}(${a})`
        : tex`\operatorname{mean}_{\text{tokens}}(${a})`,
    [Op.PATCH]: tex`\operatorname{patch}_{3,\,\text{zero}}(${a})`,
    [Op.BCE]: tex`\log(1+e^{${a}})-${b}${a}`,
    [Op.SQUARE]: tex`(${a})^2`,
    [Op.GAUSSIAN_DIP]: tex`\phi_L(${a})`,
    [Op.FIXED_DIP]: tex`\phi_{\mathrm{fixed}}(${a})`,
    [Op.CENTERED_DIP]: tex`\phi_{\mathrm{center}}(${a})`,
    [Op.CENTERED_HUBER]: tex`H_L(${a})`,
    [Op.RATIONAL_BEND]: tex`R_L(${a})`,
    [Op.DAMPED_BEND]: tex`D_L(${a})`,
    [Op.MOMENT_BALANCE]: tex`M_L(${a})`,
    [Op.BAND]: tex`B_{0.75}(${a})`,
    [Op.ROW]: tex`\operatorname{row}_{${(p.rowIndex ?? 0) + 1}}(${a})`,
    [Op.GELU]: tex`\operatorname{GELU}_{\tanh}(${a})`,
    [Op.CE]: tex`-${b}^{\top}\log\operatorname{softmax}(${a})`,
    [Op.HALF_SQUARED]: tex`\tfrac12\|${a}-(${b}-0.1\mathbf1)\|^2`,
    [Op.MEAN]: tex`\operatorname{mean}_{B}(${a})`,
    [Op.NEG]: tex`-${a}`,
    [Op.EXP]: tex`\exp(${a})`,
    [Op.LOG]: tex`\log(${a})`,
  }
  return tex`${name}=${forms[p.op]}\;\in ${shape}`
}
function rate(c: Config) {
  const x = num(c.lr)
  return c.schedule === 'Cosine'
    ? tex`\frac{${x}}{2}(1+\cos(\pi t/${c.steps}))`
    : c.schedule === 'Linear'
      ? tex`${x}(1-t/${c.steps})`
      : x
}
function optimizer(c: Config) {
  const b = num(c.momentum),
    d = num(c.decay)
  const decay = tex`d_t=g_t+${d}\,w_t`
  const adaptive = tex`\Delta_t=\eta_t\frac{d_t}{\sqrt{v_{t+1}}+10^{-8}}`
  switch (c.optimizer) {
    case 'AdamW':
      return [
        tex`\beta_1=${b},\quad \beta_2=0.999,\quad \lambda=${d}`,
        tex`m_{t+1}=\beta_1m_t+(1-\beta_1)g_t`,
        tex`v_{t+1}=\beta_2v_t+(1-\beta_2)g_t^2`,
        tex`\hat m_s=m_s/(1-\beta_1^s),\quad\hat v_s=v_s/(1-\beta_2^s)`,
        tex`\Delta_t=\eta_t\left(\frac{\hat m_{t+1}}{\sqrt{\hat v_{t+1}}+10^{-8}}+\lambda w_t\right)`,
      ]
    case 'SGD':
      return [decay, tex`m_{t+1}=${b}\,m_t+d_t,\quad\Delta_t=\eta_t m_{t+1}`]
    case 'RMSProp':
      return [decay, tex`v_{t+1}=\beta v_t+(1-\beta)d_t^2,\quad\beta=${b}`, adaptive]
    case 'AdaGrad':
      return [decay, tex`v_{t+1}=v_t+d_t^2`, adaptive]
    default:
      return [
        tex`m_{t+1}=\beta m_t+g_t,\quad \beta=${b},\quad \lambda=${d}`,
        tex`\Delta_t=U(\eta_t,g_t,w_t,m_t,\lambda,t,\beta)`,
      ]
  }
}
function Model({ c, g }: { c: Config; g: Graph }) {
  const [expanded, expand] = useState(false)
  const dense = ['MLP', 'Residual', 'Deep linear', 'Linear'].includes(c.model)
  const depth = c.model === 'Linear' ? 0 : c.depth
  const residual = c.model === 'Residual' && depth > 1
  const activation = c.model === 'Deep linear' ? 'Identity' : c.activation
  const symbols: Record<string, string> = {
    'Band 0.75': tex`B_{0.75}`,
    'Gaussian Dip': tex`\phi_L`,
    'Fixed Dip': tex`\phi_{\mathrm{fixed}}`,
    'Centered Dip': tex`\phi_{\mathrm{center}}`,
    'Centered Huber': tex`H_L`,
    'Rational Bend': tex`R_L`,
    'Damped Bend': tex`D_L`,
    'Moment Balance': tex`M_L`,
    Identity: '',
    Tanh: tex`\tanh`,
  }
  const op = symbols[activation] ?? tex`\operatorname{${activation}}`
  const huber = g.nodes.find((p) => p.op === Op.CENTERED_HUBER)?.coefficients
  const balance = g.nodes.find((p) => p.op === Op.MOMENT_BALANCE)?.coefficients
  return (
    <section>
      <h3>
        02 · Model{' '}
        <small>
          {c.model} · {g.count.toLocaleString('en-US')} parameters
        </small>
      </h3>
      {dense ? (
        <>
          <Eq>{tex`h_0=x,\quad d_0=${g.nodes[0].cols},\quad ${depth ? 'd_{1:' + depth + '}=' + c.width + ',\\quad ' : ''}d_{${depth + 1}}=${g.nodes[g.output].cols}`}</Eq>
          {residual && <Eq>{tex`h_1=${op}(xW_1+b_1)`}</Eq>}
          {depth > 0 && (
            <Eq>{tex`h_l=${op}(h_{l-1}W_l+b_l)${residual ? '+h_{l-1}' : ''},\quad ${residual ? 2 : 1}\le l\le ${depth}`}</Eq>
          )}
          <Eq>{tex`z=f_\theta(x)=h_{${depth}}W_{${depth + 1}}+b_{${depth + 1}}`}</Eq>
        </>
      ) : c.model === 'RNN' ? (
        <>
          <p>
            {depth} recurrent {depth === 1 ? 'layer' : 'layers'} · {c.width} hidden units ·{' '}
            {imageShape(c)?.side ?? 2}{' '}
            {imageShape(c) ? 'image rows, top to bottom' : 'coordinates, x then y'}. Each layer shares
            its weights and bias across time.
          </p>
          <Eq>{tex`h_t^0=x_t,\quad h_0^l=0,\quad 1\le l\le ${depth},\quad T=${imageShape(c)?.side ?? 2}`}</Eq>
          <Eq>{tex`h_t^l=${op}(h_t^{l-1}W_l+h_{t-1}^l R_l+b_l)`}</Eq>
          <Eq>{tex`z=h_T^{${depth}}W_{${depth + 1}}+b_{${depth + 1}}`}</Eq>
        </>
      ) : (
        <>
          {c.model === 'Custom' ? (
            <pre>{c.graph}</pre>
          ) : (
            <p>
              {c.depth}{' '}
              {c.model === 'Transformer'
                ? 'single-head pre-norm attention blocks with learned positions and a 2× feed-forward expansion'
                : 'width-three convolution layers with zero padding'}{' '}
              · {c.width} channels · {c.activation} · {imageShape(c)?.side ?? 2}{' '}
              {imageShape(c) ? 'image rows' : 'tokens'} with mean pooling.
            </p>
          )}
          <Eq>{tex`z=f_\theta(x)=T_{${g.output}}`}</Eq>
        </>
      )}
      {g.nodes.some((p) => p.op === Op.BAND) && (
        <>
          <p>Band 0.75 passes inputs between −0.75 and 0.75 through unchanged.</p>
          <Eq>{tex`c=\operatorname{clip}(x,-0.75,0.75),\quad r=x-c`}</Eq>
          <Eq>{tex`B_{0.75}(x)=c+\frac{r}{\sqrt{1+16r^2}},\quad B'_{0.75}(x)=(1+16r^2)^{-3/2}`}</Eq>
        </>
      )}
      {[Op.GAUSSIAN_DIP, Op.FIXED_DIP, Op.CENTERED_DIP].map((op) => {
        const dip = g.nodes.find((p) => p.op === op)?.coefficients
        if (!dip) return null
        const symbol = symbols[ops[op]]
        return (
          <div key={op}>
            <p>
              {ops[op]} · α = {dip.alpha.toFixed(6)} · shared across layers, held constant during
              training
            </p>
            <Eq>{tex`${symbol}(x)=${dip.a.toFixed(7)}x+${dip.c.toFixed(7)}-${dip.b.toFixed(7)}e^{-x^2/2}`}</Eq>
            <Eq>{tex`${symbol}'(x)=${dip.a.toFixed(7)}+${dip.b.toFixed(7)}x\,e^{-x^2/2}`}</Eq>
            {op === Op.CENTERED_DIP && (
              <p>
                The offset gives zero mean under a standard normal input. Its slope variance matches
                Centered Huber at the same depth.
              </p>
            )}
          </div>
        )
      })}
      {huber && (
        <>
          <p>
            Centered Huber · quadratic in the center, linear outside ±2.5. At either join, curvature
            probes use the inner second derivative.
          </p>
          <Eq>{tex`q=\operatorname{clip}(x,-2.5,2.5),\quad H_L(x)=a x + b q(x-q/2)+c`}</Eq>
          <Eq>{tex`a=${huber.a.toFixed(7)},\quad b=${huber.b.toFixed(7)},\quad c=${huber.c.toFixed(7)}`}</Eq>
          <Eq>{tex`H'_L(x)=a+b q,\quad \alpha=\min(0.1,0.5/L)`}</Eq>
        </>
      )}
      {[Op.RATIONAL_BEND, Op.DAMPED_BEND].map((op) => {
        const bend = g.nodes.find((p) => p.op === op)?.coefficients
        if (!bend) return null
        const symbol = symbols[ops[op]]
        return (
          <div key={op}>
            <p>
              {ops[op]} ·{' '}
              {op === Op.DAMPED_BEND
                ? 'Stronger damping reduces the spread across random initializations.'
                : 'A centered quadratic and an odd correction share one denominator.'}{' '}
              The slope stays above 0.16.
            </p>
            <Eq>{tex`w=(1+dx^2)^{-1},\quad u=(bx+c(x^2-\mu))w`}</Eq>
            <Eq>{tex`${symbol}(x)=ax+u,\quad ${symbol}'(x)=a+(b+2x(c-du))w`}</Eq>
            <Eq>{tex`a=${bend.a.toFixed(7)},\quad b=${bend.b.toFixed(7)},\quad c=${bend.c.toFixed(7)}`}</Eq>
            <Eq>{tex`d=${bend.d},\quad \mu\approx ${bend.mu?.toFixed(7)}`}</Eq>
            <p>
              With standard normal inputs the output has mean zero and variance one. Coefficients depend
              on hidden depth and stay fixed during training.
            </p>
          </div>
        )
      })}
      {balance && (
        <>
          <p>
            Moment Balance · for symmetric inputs, each application moves the mean square{' '}
            {Number((100 * balance.alpha).toPrecision(4))}% of the way to 1. Learned weights and biases
            can change this behavior.
          </p>
          <Eq>{tex`\beta=\min(0.02,1-e^{-1/(8L)})\approx${balance.alpha.toFixed(7)},\quad k\approx${balance.a.toFixed(7)}`}</Eq>
          <Eq>{tex`w=(1+2\beta x^2)^{-1},\quad r=kx^2w,\quad v=\sqrt{\beta}(r-1)`}</Eq>
          <Eq>{tex`h=\sqrt{1-\beta+\beta k w(2-r)},\qquad M_L(x)=xh+v`}</Eq>
          <Eq>{tex`\tfrac12\left(M_L(x)^2+M_L(-x)^2\right)=(1-\beta)x^2+\beta`}</Eq>
          <p>
            The constant k makes the output mean zero for standard normal inputs. Depth counts hidden
            layers, including for an RNN that shares its weights over time.
          </p>
        </>
      )}
      <details onToggle={(e) => expand(e.currentTarget.open)}>
        <summary>All {g.nodes.length} tensor equations and shapes</summary>
        <p>
          Per-example shapes. Biases broadcast over rows. Normalization and softmax operate across
          columns.
        </p>
        {expanded &&
          g.nodes.map((p) => (
            <div className="tensor-equation" key={p.id}>
              <small>
                #{p.id} · {ops[p.op]}
              </small>
              <Eq>{expression(g, p)}</Eq>
            </div>
          ))}
      </details>
    </section>
  )
}
function Specification({ r, draft, step }: { r: Run; draft: boolean; step: number }) {
  const stages = phases(r)
  const index = stages.findIndex((a) => step < a.stop)
  const [override, choose] = useState<{ step: number; index: number }>()
  const selected = override?.step === step ? override.index : index < 0 ? stages.length - 1 : index
  const { start, stop, c, path } = stages[selected]
  const g = useMemo(() => {
    try {
      return validate(c)
    } catch (err) {
      return String(err)
    }
  }, [c])
  if (typeof g === 'string') return <p role="alert">{g}</p>
  const image = imageShape(c)
  const loss =
    image && c.loss === 'Cross-entropy'
      ? tex`-y^\top\log \operatorname{softmax}(z)`
      : image && c.loss === 'Half-squared'
        ? tex`\tfrac12\|z-(y-0.1\mathbf1)\|_2^2`
        : image && c.loss === 'MSE'
          ? tex`\tfrac{1}{10}\|\operatorname{softmax}(z)-y\|_2^2`
          : c.loss === 'Cross-entropy'
            ? tex`\log(1+e^z)-yz`
            : c.loss === 'MSE'
              ? tex`(\sigma(z)-y)^2`
              : ref(g.nodes.at(-2)!)
  const wide = c.precision === 'FP64'
  const scale = num(c.scale)
  const init =
    c.init === 'Normal'
      ? tex`\mathcal N(0,${scale}^2/d_\text{in})`
      : tex`\mathcal U(-a,a),\quad a=${scale}\sqrt{\frac{6}{d_\text{in}${c.init === 'Xavier' ? tex`+d_\text{out}` : ''}}}`
  const current = Math.max(start, Math.min(step, stop - 1))
  return (
    <>
      {stages.length > 1 && (
        <label className="fieldbox">
          Training phase
          <select value={selected} onChange={(e) => choose({ step, index: +e.target.value })}>
            {stages.map((v, i) => (
              <option key={i} value={i}>
                Steps {v.start} → {v.stop} · {v.c.schedule} · η {v.c.lr}
              </option>
            ))}
          </select>
        </label>
      )}
      <section>
        <h3>
          01 · Data{' '}
          <small>
            {c.dataset} · {image ? '10 classes' : 'binary classification'}
          </small>
        </h3>
        {image ? (
          <>
            <Eq>{tex`x_i\in\mathbb R^{${image.features}},\quad y_i\in\{e_1,\ldots,e_{10}\}`}</Eq>
            <p>
              {image.original} × {image.original} → {image.side} × {image.side} × {image.channels}{' '}
              {image.pool > 1 ? 'by ' + image.pool + ' × ' + image.pool + ' average pooling' : ''}.
              Standardized by training channel, flattened in row, column, channel order. Data seed{' '}
              {c.dataSeed}. Disjoint subsets from the official training split.
            </p>
          </>
        ) : (
          <>
            <Eq>{tex`x_i\in\mathbb R^{2},\quad y_i\in\{0,1\}`}</Eq>
            <Eq>{tex`\epsilon_i\sim\mathcal N(0,\sigma_x^2 I_2),\quad \sigma_x=${num(c.noise)}`}</Eq>
            <p>
              Additive noise · data seeds {c.dataSeed} and {c.dataSeed + 79219}.
            </p>
          </>
        )}
        <p>
          {c.size} training and {validationSize(c)} validation examples.{' '}
          {c.batch === c.size
            ? 'Full batch in dataset order.'
            : 'Shuffled each epoch, carrying batches across epoch boundaries.'}
        </p>
      </section>
      <Model c={c} g={g} />
      <section>
        <h3>
          03 · Objective <small>{c.loss}</small>
        </h3>
        <Eq>{tex`\ell(z,y)=${loss}`}</Eq>
        {c.loss === 'Custom' && <pre>{c.objective}</pre>}
        <Eq>{tex`L_t(\theta)=\frac{1}{${c.batch}}\sum_{i\in B_t}\ell(f_\theta(x_i),y_i),\quad g_t=\nabla_\theta L_t(\theta_t)`}</Eq>
      </section>
      <section>
        <h3>
          04 · Initialization{' '}
          <small>
            {c.init} · seed {c.seed}
          </small>
        </h3>
        <Eq>{tex`W_{ij}\sim ${init}`}</Eq>
        <p>
          {c.model === 'RNN' &&
            'Each recurrent matrix R starts orthogonal (a cosine basis with seeded row signs). Training updates R without constraints. '}
          Biases and optimizer buffers start at zero. The run seed fixes initialization, minibatch order
          and stochastic rounding.
        </p>
      </section>
      <section>
        <h3>
          05 · Update rule{' '}
          <small>
            {c.optimizer} · {c.schedule}
          </small>
        </h3>
        <Eq>{tex`\eta_t=${rate(c)},\quad ${start}\le t<${stop}`}</Eq>
        {!draft && stop > start && (
          <p>
            Update at step {current} uses η = {lrAt(c, current)}. Batch size {c.batch}.
          </p>
        )}
        {optimizer(c).map((eq) => (
          <Eq key={eq}>{eq}</Eq>
        ))}
        {c.optimizer === 'Custom' && <pre>U = {c.update}</pre>}
        <Eq>
          {master(c.precision)
            ? tex`w_{t+1}=w_t-\Delta_t,\quad\theta_{t+1}=Q(w_{t+1})`
            : tex`\theta_{t+1}=Q(w_t-\Delta_t),\quad w_t=\theta_t`}
        </Eq>
      </section>
      <section>
        <h3>
          06 · Numerics{' '}
          <small>
            {c.precision} · {path || c.backend}
          </small>
        </h3>
        <p>
          Q denotes parameter storage. {precisionInfo(c.precision)} Activations{' '}
          {wide ? 'FP64' : c.actFormat} · adjoints {wide ? 'FP64' : c.gradFormat} · requested backend{' '}
          {c.backend}.
        </p>
      </section>
      <section>
        <h3>
          07 · Measurements <small>{c.record} recording</small>
        </h3>
        <p>
          Training every step · validation every {c.valid} steps and at the end.{' '}
          {c.probe
            ? 'Largest Hessian eigenvalue every ' +
              c.probe +
              ' steps and at the end on the first ' +
              (c.probeSize || c.size) +
              ' training examples. Up to ' +
              c.iters +
              ' Lanczos iterations in ' +
              (c.probeFormat === 'Same' ? (wide ? 'FP64' : 'FP32') : c.probeFormat) +
              '.'
            : 'Hessian probes disabled.'}
        </p>
        {c.probe > 0 && c.optimizer === 'SGD' && !c.decay && c.momentum < 1 && (
          <Eq>{tex`\rho_t=\frac{\eta_t\lambda_{\max}(H_t)}{2(1+\beta)},\quad \beta=${num(c.momentum)}`}</Eq>
        )}
        {c.timing === 'Monitor' && (
          <>
            <p>Monitor the first loss rise. Forecast up to 32 steps from the first alarm.</p>
            <Eq>{tex`T=\min\{t:L_t\ge 1.10\min_{0\le i\le t}L_i\}`}</Eq>
            <Eq>{tex`q_t=\tfrac1{16}(u_{t-1}-3u_{t-2}+3u_{t-3}-u_{t-4})`}</Eq>
          </>
        )}
      </section>
      <details>
        <summary>Exact configuration JSON</summary>
        <pre>{JSON.stringify(c, null, 2)}</pre>
      </details>
    </>
  )
}
export function Dock({ run, step, unpin }: { run: Run; step: number; unpin: () => void }) {
  return (
    <div className="setup-dock">
      <div className="config-title">
        <h2>{runName(run.id)} · Setup</h2>
        <div className="spacer" />
        <button className="icon" title="Unpin setup" onClick={unpin}>
          <PinOff />
        </button>
      </div>
      <div className="dialog-body setup-body">
        <Specification key={run.id + '-' + run.c.steps} r={run} step={step} draft={false} />
      </div>
    </div>
  )
}
export default function RunSetup({
  run,
  draft,
  other,
  step,
  close,
  trial,
  pin,
}: {
  run?: Run
  draft: Config
  other?: Run
  step: number
  close: () => void
  trial?: boolean
  pin?: () => void
}) {
  const [source, select] = useState(run ? 'run' : 'draft')
  const active = source === 'run' ? run : source === 'other' ? other : undefined
  const r = active ?? {
    id: 0,
    c: draft,
    path: '',
    rows: [],
    states: [],
    done: false,
    divergent: false,
    ms: 0,
  }
  const data = {
    schema: 'webrun.training/v1',
    phases: phases(r),
    completedSteps: active?.rows.at(-1)?.t ?? 0,
    parent: active?.parent,
    fork: active?.fork,
  }
  return (
    <Modal name="Run setup" close={close} wide>
      <div className="setup-tabs">
        {run && (
          <button className={source === 'run' ? 'selected' : ''} onClick={() => select('run')}>
            {trial ? 'Trial ' + run.id : runName(run.id)}
          </button>
        )}
        {other && (
          <button className={source === 'other' ? 'selected' : ''} onClick={() => select('other')}>
            {runName(other.id)}
          </button>
        )}
        <button className={source === 'draft' ? 'selected' : ''} onClick={() => select('draft')}>
          Draft
        </button>
        <div className="spacer" />
        {pin && active === run && (
          <button className="pin-setup" onClick={pin}>
            <Pin />
            Pin setup
          </button>
        )}
        <button
          title="Export setup JSON"
          className="icon"
          onClick={() => download('training-setup.json', JSON.stringify(data, null, 2))}
        >
          <Download />
        </button>
      </div>
      <div key={source} className="dialog-body setup-body">
        <Specification
          r={r}
          draft={!active}
          step={active === run ? step : (active?.rows.at(-1)?.t ?? 0)}
        />
      </div>
    </Modal>
  )
}
