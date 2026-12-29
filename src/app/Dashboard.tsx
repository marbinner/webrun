import type { Graph } from '../graph'
import { useUpdatePanels } from './UpdatePanels'
import { Events, StudyDialog } from './Stability'
import { analyze, supportsRatio } from '../stability'
import { ImagePredictions } from './ImagePredictions'
import { imageSources } from '../images'
import { useEffect, useState, useMemo, type ReactNode } from 'react'
import { Board } from '../board'
import {
  PanelPicker,
  visible,
  type Choices,
  type PanelChoice,
  type usePanelSelection,
} from './PanelPicker'
import { runPanels } from './runPanels'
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
import { Plot, Boundary, getSeries, amber, mint, purple, palette, Pick } from '../plots'
import { type Run, runName, last, configAt } from '../run'

function latestMeasurement(rows: Run['rows'], t: number, key: 'acc' | 'lambda') {
  for (let i = Math.min(t, rows.length - 1); i >= 0; i--)
    if (rows[i].t <= t && rows[i][key] != null) return rows[i]
}

export function Dashboard({
  selection,
  closePicker,
  graph,
  run: r,
  other,
  t,
  select,
  view,
  onVisibility,
  previewSweep,
}: {
  selection: ReturnType<typeof usePanelSelection>
  closePicker?: () => void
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
  const [choices, save] = selection
  const updates = useUpdatePanels(graph, r, other, props, choices)
  useEffect(() => {
    if (choices.boundary === false) onVisibility(false)
  }, [choices.boundary, onVisibility])
  const valid = latestMeasurement(rows, t, 'acc')
  const probe = latestMeasurement(rows, t, 'lambda')
  // Rows append in place during training. Cursor movement and inspection
  // responses should only update the markers, never rebuild all the series.
  const { layers, objective, grads, showRef, curve, standard } = useMemo(
    () => dashboardSeries(r, other, gradient, curvature, choices),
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
      choices,
      curvature,
    ],
  )
  const edge = supportsRatio(c)
  const timing = c.timing === 'Monitor'
  const trends = choices.drift || choices.rise
  const study = useMemo(
    () => (edge || timing || trends ? analyze(r) : undefined),
    [r, rows, rows.length, edge, timing, trends],
  )
  const reference = useMemo(
    () => (other && (trends || (edge && supportsRatio(other.c))) ? analyze(other) : undefined),
    [other, other?.rows, other?.rows.length, trends, edge],
  )
  const observations = useMemo(() => {
    const panels = []
    if (edge && study)
      panels.push({
        id: 'edge',
        group: 'Stability' as const,
        defaultOn: true,
        summary: 'Curvature vs. SGD stability limit',
        title: 'Edge ratio',
        info: 'ηλmax / (2(1 + β)) for SGD with velocity momentum β. Above 1 the sharpest positive quadratic mode is unstable. Mini-batches, rounding and varying rates make this a local guide only.',
        series: [
          { name: other ? runName(r.id) : 'Ratio', ys: study.ratios, color: amber },
          ...(reference && other && supportsRatio(other.c)
            ? [{ name: runName(other.id), ys: reference.ratios, color: purple, dash: true }]
            : []),
          { name: 'Edge', ys: rows.map(() => 1), color: mint, dash: true },
        ],
      })
    if (timing)
      panels.push({
        id: 'mode',
        group: 'Stability' as const,
        defaultOn: true,
        summary: 'Growth and sign alternation',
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
      group: 'Training' as const,
      summary: '10-step moving average',
      title: 'Loss trend',
      info: 'Raw training loss and a trailing mean of up to ten consecutive steps. Short increases can coexist with a longer decline.',
      series: !choices.drift
        ? []
        : [
            { name: other ? runName(r.id) : 'Mean', ys: study?.smooth ?? [], color: mint },
            other
              ? { name: runName(other.id), ys: reference?.smooth ?? [], color: purple, dash: true }
              : getSeries(rows, 'loss', 'Batch', purple),
          ],
    })
    panels.push({
      id: 'rise',
      group: 'Training' as const,
      summary: 'Increase above best batch loss',
      title: 'Rise from minimum',
      info: '100 × (loss / running minimum − 1). The first value at or above 10% defines a timing event. Comparing changing training batches can introduce noise.',
      series: !choices.rise
        ? []
        : [
            { name: other ? runName(r.id) : 'Rise (%)', ys: study?.rise ?? [], color: purple },
            ...(other
              ? [{ name: runName(other.id), ys: reference?.rise ?? [], color: mint, dash: true }]
              : []),
            { name: '10%', ys: rows.map(() => 10), color: amber, dash: true },
          ],
    })
    return panels
  }, [study, edge, timing, reference, r, other, rows, rows.length, choices])
  const panels: (PanelChoice & { content: ReactNode })[] = [
    ...[...profilePanels, ...dipPanels, ...bandPanels].map((item) => ({
      ...item,
      title: item.content.props.title,
      group: 'Activation' as const,
      defaultOn: true,
      summary: item.id.includes('-')
        ? 'Interactive activation comparison'
        : 'Activation preview controls',
    })),
    {
      id: 'boundary',
      group: 'Overview',
      defaultOn: true,
      title: imageSources[c.dataset] ? 'Validation images' : 'Decision boundary',
      summary: imageSources[c.dataset]
        ? 'Predictions on held-out images'
        : 'Predictions across the input plane',
      content: imageSources[c.dataset] ? (
        <ImagePredictions c={c} view={view} onVisibility={onVisibility} />
      ) : (
        <Boundary onVisibility={onVisibility} c={c} acc={valid?.acc} view={view} />
      ),
    },
    {
      id: 'objective',
      group: 'Overview',
      defaultOn: true,
      title: 'Loss',
      summary: 'Training and validation objective',
      content: (
        <Plot
          {...props}
          title="Loss"
          info="Mean objective on each training batch and the held-out validation set. Compare overlays training losses. Select a step to inspect it."
          series={objective}
        />
      ),
    },
    {
      id: 'gradients',
      group: 'Overview',
      defaultOn: true,
      title: 'Gradient norm',
      summary: 'Global or per-layer magnitude',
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
            group: 'Overview' as const,
            defaultOn: true,
            title: 'Hessian eigenvalue',
            summary: 'Largest estimated curvature',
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
    ...(study && (edge || timing)
      ? [
          {
            id: 'events',
            group: 'Stability' as const,
            defaultOn: true,
            title: timing ? 'Spike timing' : 'Stability events',
            summary: 'Events and detailed analysis',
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
    ...[...observations, ...standard].map((plot) => ({
      ...plot,
      content: <Plot {...props} title={plot.title} info={plot.info} series={plot.series} />,
    })),
    ...updates,
  ]
  // Keep the overview in place when adding an optional chart. Saved drag
  // order takes precedence in Board.
  const active = panels
    .filter((panel) => visible(panel, choices))
    .sort((a, b) => Number(!!b.defaultOn) - Number(!!a.defaultOn))
  return (
    <>
      {dialog && study && (
        <StudyDialog r={r} t={t} analysis={study} close={() => show(false)} select={select} />
      )}
      {closePicker && <PanelPicker panels={panels} selection={selection} close={closePicker} />}
      {active.length ? (
        <Board
          name={
            profilePanels.length
              ? 'profiles-dashboard'
              : bandPanels.length
                ? 'band-dashboard'
                : 'dashboard'
          }
          items={active}
        />
      ) : (
        <div className="panel-empty">
          <p>None of your selected panels are available for this run.</p>
          <button className="secondary" onClick={() => save({})}>
            Restore defaults
          </button>
        </div>
      )}
    </>
  )
}
function dashboardSeries(
  r: Run,
  other: Run | undefined,
  gradient: string,
  curvature: string,
  choices: Choices,
) {
  const { c, rows } = r
  const layers = rows[0]?.layers.length ?? 0
  const idx = Number(gradient.split(' ')[1]) - 1
  const gkey = Number.isInteger(idx) && idx < layers ? idx : 'grad'
  const compare = (k: 'loss' | 'grad' | 'lambda' | number, color: string) =>
    other ? [getSeries(other.rows, k, runName(other.id), color, true)] : []
  const grads =
    choices.gradients === false
      ? []
      : gradient === 'By layer' && !other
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
  const curve =
    choices.hessian === false || !(c.probe || other?.c.probe)
      ? []
      : [getSeries(rows, 'lambda', other ? runName(r.id) : 'λmax', amber), ...compare('lambda', purple)]
  if (curve.length && showRef && curvature === 'With 2/η')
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
  const objective =
    choices.objective === false
      ? []
      : [
          getSeries(rows, 'loss', other ? runName(r.id) : 'Train', purple),
          ...(other ? compare('loss', mint) : [getSeries(rows, 'val', 'Validation', mint)]),
        ]
  return { layers, objective, grads, showRef, curve, standard: runPanels(r, other, choices) }
}
