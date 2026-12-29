import type { Graph } from '../graph'
import { useUpdatePanels } from './UpdatePanels'
import { Events, StudyDialog } from './Stability'
import { analyze, supportsRatio } from '../stability'
import { ImagePredictions } from './ImagePredictions'
import { imageSources } from '../images'
import { useState, useMemo } from 'react'
import { Board } from '../board'
import { lrAt } from '../config'
import { type Surface } from '../engine'
import {
  presetFor,
  dipExperiment,
  profileExperiments,
  bandRnn,
  bandMlp,
  type Experiment,
} from '../experiments'
import { useDipPanels } from './GaussianDip'
import { useProfilePanels } from './ActivationProfiles'
import { useBandPanels } from './Band'
import { fmt } from '../format'
import { Plot, Boundary, getSeries, amber, mint, purple, palette, Pick, Options } from '../plots'
import { type Run, runName, last, configAt } from '../run'

function latestMeasurement(rows: Run['rows'], t: number, key: 'acc' | 'lambda') {
  for (let i = Math.min(t, rows.length - 1); i >= 0; i--)
    if (rows[i].t <= t && rows[i][key] != null) return rows[i]
}

export function Dashboard({
  graph,
  run: r,
  other,
  t,
  select,
  view,
  onVisibility,
  previewSweep,
}: {
  graph: Graph
  run: Run
  other?: Run
  t: number
  select: (i: number) => void
  view?: Surface
  onVisibility: (visible: boolean) => void
  previewSweep: (experiment: Experiment) => void
}) {
  const preset = useMemo(() => presetFor(r.c), [r.c])
  const chart = preset?.chart
  const [dialog, show] = useState(false)
  const [hover, onHover] = useState<number>(),
    [gradient, setGrad] = useState<string>(chart === 'By layer' ? chart : 'Global'),
    [loss, setLoss] = useState('Loss'),
    [curvature, setCurve] = useState<string>(chart === 'With 2/η' ? chart : 'Hessian')
  const c = r.c,
    rows = r.rows
  const dipPanels = useDipPanels(c, preset === dipExperiment ? () => previewSweep(preset) : undefined)
  const bandPanels = useBandPanels(
    c,
    preset === bandRnn || preset === bandMlp ? () => previewSweep(preset) : undefined,
  )
  const profilePanels = useProfilePanels(
    c,
    preset && profileExperiments.includes(preset) ? () => previewSweep(preset) : undefined,
  )
  const props = {
    steps: Math.max(1, r.cancelled ? last(r) : c.steps, other?.c.steps ?? 0),
    t,
    select,
    hover,
    onHover,
  }
  const updates = useUpdatePanels(graph, r, other, props)
  const valid = latestMeasurement(rows, t, 'acc')
  const probe = latestMeasurement(rows, t, 'lambda')
  // Rows append in place during training. Cursor movement and inspection
  // responses should only update the markers, never rebuild all the series.
  const { layers, objective, grads, showRef, curve, standard } = useMemo(
    () => dashboardSeries(r, other, gradient, loss, curvature),
    [
      r,
      rows,
      rows.length,
      r.cancelled,
      other,
      other?.rows,
      other?.rows.length,
      other?.cancelled,
      gradient,
      loss,
      curvature,
    ],
  )
  const edge = supportsRatio(c)
  const timing = c.timing === 'Monitor'
  const study = useMemo(() => (edge || timing ? analyze(r) : undefined), [r, rows.length, edge, timing])
  const reference = useMemo(
    () => (other && supportsRatio(other.c) ? analyze(other) : undefined),
    [other, other?.rows.length],
  )
  const observations = useMemo(() => {
    if (!study) return []
    const panels = []
    if (edge)
      panels.push({
        id: 'edge',
        title: 'Edge ratio',
        info: 'ηλmax / (2(1 + β)) for SGD with velocity momentum β. Above 1 the sharpest positive quadratic mode is unstable. Mini-batches, rounding and varying rates make this a local guide only.',
        series: [
          { name: other ? runName(r.id) : 'Ratio', ys: study.ratios, color: amber },
          ...(reference
            ? [{ name: runName(other!.id), ys: reference.ratios, color: purple, dash: true }]
            : []),
          { name: 'Edge', ys: rows.map(() => 1), color: mint, dash: true },
        ],
      })
    if (timing)
      panels.push({
        id: 'mode',
        title: 'Alternating mode',
        info: 'Growth is the ratio of consecutive filtered update norms. The alarm also requires strong anti-alignment and a small implied contribution to loss. Monitoring ends at the first alarm or event.',
        series: [
          { name: 'Growth', ys: rows.map((m) => m.signal?.r), color: amber },
          { name: '−cos', ys: rows.map((m) => (m.signal ? -m.signal.cos : undefined)), color: mint },
          { name: 'Gate', ys: rows.map(() => 1.08), color: purple, dash: true },
        ],
      })
    panels.push({
      id: 'drift',
      title: 'Loss trend',
      info: 'Raw training loss and a trailing mean of up to ten consecutive steps. Short increases can coexist with a longer decline.',
      series: [
        getSeries(rows, 'loss', 'Batch', purple),
        { name: 'Mean', ys: study.smooth, color: mint },
      ],
    })
    panels.push({
      id: 'rise',
      title: 'Rise from minimum',
      info: '100 × (loss / running minimum − 1). The first value at or above 10% defines a timing event. Comparing changing training batches can introduce noise.',
      series: [
        { name: 'Rise (%)', ys: study.rise, color: purple },
        { name: '10%', ys: rows.map(() => 10), color: amber, dash: true },
      ],
    })
    return panels
  }, [study, edge, timing, reference, r, other, rows])
  return (
    <>
      {dialog && study && (
        <StudyDialog r={r} t={t} analysis={study} close={() => show(false)} select={select} />
      )}
      <Board
        name={
          profilePanels.length
            ? 'profiles-dashboard'
            : bandPanels.length
              ? 'band-dashboard'
              : 'dashboard'
        }
        items={[
          ...profilePanels,
          ...dipPanels,
          ...bandPanels,
          {
            id: 'boundary',
            content: imageSources[c.dataset] ? (
              <ImagePredictions c={c} view={view} onVisibility={onVisibility} />
            ) : (
              <Boundary onVisibility={onVisibility} c={c} acc={valid?.acc} view={view} />
            ),
          },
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
                series={objective}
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
          ...(c.probe || other?.c.probe
            ? [
                {
                  id: 'hessian',
                  content: (
                    <Plot
                      {...props}
                      title="Hessian eigenvalue"
                      action={
                        showRef && (
                          <Pick
                            label="Stability reference"
                            options={['Hessian', 'With 2/η']}
                            value={curvature}
                            set={setCurve}
                          />
                        )
                      }
                      annotation={
                        !showRef && (
                          <span className="subtle">
                            {!c.probe
                              ? 'Off'
                              : !probe
                                ? 'Lanczos'
                                : !Number.isFinite(probe.lambda) || !Number.isFinite(probe.residual)
                                  ? 'Probe failed'
                                  : (probe.residual ?? Infinity) >
                                      1e-4 * Math.max(1e-6, Math.abs(probe.lambda!))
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
              ]
            : []),
          ...(study
            ? [
                {
                  id: 'events',
                  content: (
                    <Events
                      r={r}
                      analysis={study}
                      select={select}
                      open={() => {
                        select(t)
                        show(true)
                      }}
                    />
                  ),
                },
              ]
            : []),
          ...observations.map(({ id, ...plot }) => ({ id, content: <Plot {...props} {...plot} /> })),
          ...updates,
          ...standard.map(({ id, ...plot }) => ({ id, content: <Plot {...props} {...plot} /> })),
        ]}
      />
    </>
  )
}
function dashboardSeries(
  r: Run,
  other: Run | undefined,
  gradient: string,
  loss: string,
  curvature: string,
) {
  const { c, rows } = r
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
    !!c.probe &&
    c.optimizer === 'SGD' &&
    !c.momentum &&
    c.batch === c.size &&
    c.schedule === 'Constant' &&
    !c.decay
  const curve = [
    getSeries(rows, 'lambda', other ? runName(r.id) : 'λmax', amber),
    ...compare('lambda', purple),
  ]
  if (showRef && curvature === 'With 2/η')
    curve.push({
      name: '2/η',
      color: mint,
      ys: rows.map((m) => {
        const phase = configAt(r, m.t)
        return phase.optimizer === 'SGD' &&
          !phase.momentum &&
          phase.schedule === 'Constant' &&
          !phase.decay
          ? 2 / phase.lr
          : undefined
      }),
      dash: true,
    })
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
    return { id, title, info, series: [line(r), ...(other ? [line(other)] : [])] }
  }
  const objective = [
    getSeries(
      rows,
      lkey,
      other ? runName(r.id) : lkey === 'loss' ? 'Train' : lkey === 'acc' ? 'Validation' : loss,
      purple,
    ),
    ...(other
      ? compare(lkey, mint)
      : lkey === 'loss'
        ? [getSeries(rows, 'val', 'Validation', mint)]
        : []),
  ]
  return {
    layers,
    objective,
    grads,
    showRef,
    curve,
    standard: [
      standard(
        'accuracy',
        'Validation accuracy',
        'Correct (%)',
        imageSources[c.dataset]
          ? 'Held-out examples whose largest logit has the true label.'
          : 'Percentage of held-out examples classified correctly with a zero logit threshold.',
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
        (m, q) => (m.t < (q.cancelled ? last(q) : q.c.steps) ? lrAt(configAt(q, m.t), m.t) : undefined),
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
    ],
  }
}
