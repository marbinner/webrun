import { useState, useEffect } from 'react'
import { ChevronLeft, ChevronRight, Pause, Play, SkipBack, SkipForward } from 'lucide-react'
import { Board } from '../board'
import { lrAt } from '../config'
import { type View } from '../engine'
import { fmt } from '../format'
import { Plot, Boundary, getSeries, amber, mint, purple, palette, Pick, Options } from '../plots'
import { type Run, runName, last, configAt } from '../run'

export function Dashboard({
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
export function Timeline({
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
