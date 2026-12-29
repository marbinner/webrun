import { useMemo, useState, type ComponentProps } from 'react'
import { type Graph, compile } from '../graph'
import { symbolFor } from '../observables'
import { Plot, Pick, amber, mint, purple, blue, pink } from '../plots'
import { last, runName, type Run } from '../run'
import { useTrace, type Metric, type Trace } from './useTrace'
import { visible, type Choices, type PanelChoice } from './PanelPicker'

type Cursor = Pick<ComponentProps<typeof Plot>, 't' | 'steps' | 'select' | 'hover' | 'onHover'>
type Diagnostic = PanelChoice & { expr: string; gradient?: string; color: string; info: string }

function diagnostics(x: string) {
  const u = `stored_update(${x})`,
    g = `grad(${x})`,
    proposal = `update(${x})`
  const plots: Diagnostic[] = []
  function add(
    group: PanelChoice['group'],
    id: string,
    title: string,
    summary: string,
    expr: string,
    info: string,
    color = blue,
    gradient?: string,
  ) {
    plots.push({
      id,
      title,
      summary,
      group,
      info,
      color,
      expr,
      gradient,
      defaultOn: id === 'condition',
      keywords: gradient ? 'update gradient SVD matrix singular values' : 'matrix',
    })
  }
  function spectrum(
    id: string,
    title: string,
    summary: string,
    formula: (a: string) => string,
    info: string,
    color = mint,
  ) {
    add(
      id === 'condition' ? 'Overview' : 'Spectrum',
      id,
      title,
      summary,
      formula(u),
      info,
      color,
      formula(g),
    )
  }
  const cutoff = 'The cutoff is σmax × the longer dimension × FP64 epsilon.'
  spectrum(
    'condition',
    'Condition number',
    'Scaling of updates and gradients',
    (a) => `condition_number(${a})`,
    'κ₂ = σmax / σmin. High values indicate very uneven scaling. Triangles mark rank-deficient matrices (∞). A zero matrix has undefined κ. ' +
      cutoff,
    amber,
  )
  spectrum(
    'rank',
    'Stable rank',
    'Energy across directions',
    (a) => `stable_rank(${a})`,
    'Sum of squared singular values divided by the largest squared singular value. Near 1 means one direction dominates. Undefined for a zero matrix.',
  )
  spectrum(
    'effective-rank',
    'Effective rank',
    'Entropy of the singular values',
    (a) => `effective_rank(${a})`,
    'Exponential of the entropy of singular values normalized by their sum. Equal singular values contribute equally. Undefined for a zero matrix.',
  )
  spectrum(
    'numerical-rank',
    'Numerical rank',
    'Count of resolved directions',
    (a) => `numerical_rank(${a})`,
    'Number of singular values above the numerical cutoff. ' + cutoff,
  )
  spectrum(
    'sigma-max',
    'Spectral norm',
    'Largest singular value',
    (a) => `max(singular_values(${a}))`,
    'Largest stretch of a unit vector by this matrix.',
    blue,
  )
  spectrum(
    'sigma-min',
    'Smallest singular value',
    'Weakest singular direction',
    (a) => `min(singular_values(${a}))`,
    'Smallest of min(rows, columns) singular values, before applying a rank cutoff. Tiny values can be dominated by rounding.',
    blue,
  )
  spectrum(
    'energy',
    'Leading energy',
    'Share in the top direction',
    (a) => `100 / stable_rank(${a})`,
    'Percentage of squared Frobenius norm in the leading singular direction. Undefined for a zero matrix.',
    amber,
  )

  add(
    'Updates',
    'step-quality',
    'Descent alignment',
    'Direction vs. steepest descent',
    `-cosine(${g}, ${u})`,
    'Cosine of the stored update and the negative gradient. +1 follows steepest descent, 0 is orthogonal and −1 points uphill. Undefined when either is zero.',
  )
  add(
    'Updates',
    'relative-step',
    'Relative step',
    'Update size vs. weight size',
    `norm(${u}) / norm(${x})`,
    'Frobenius norm of the stored change divided by the weight norm before the step.',
  )
  add(
    'Updates',
    'update-norm',
    'Update norm',
    'Total size of the stored change',
    `norm(${u})`,
    'Frobenius norm of the stored update.',
  )
  add(
    'Updates',
    'update-rms',
    'Update RMS',
    'Typical change per entry',
    `rms(${u})`,
    'Root mean square of the changes across all entries, including zeros.',
  )
  add(
    'Updates',
    'update-peak',
    'Peak update',
    'Largest absolute change',
    `max(abs(${u}))`,
    'Largest absolute change of any entry in this matrix.',
    amber,
  )
  add(
    'Updates',
    'update-density',
    'Update density',
    'Fraction of entries changed',
    `fraction(${u})`,
    'Fraction of matrix entries that changed in storage, including the effect of rounding.',
    mint,
  )
  add(
    'Updates',
    'effective-step',
    'Step per gradient',
    'Update norm vs. gradient norm',
    `norm(${u}) / norm(${g})`,
    '‖ΔW‖ / ‖∇W‖. For plain SGD without momentum, decay or rounding, this equals the learning rate.',
  )
  add(
    'Updates',
    'linear-loss',
    'Predicted loss change',
    'First-order effect of this step',
    `sum(${u} * ${g})`,
    'Inner product of this matrix’s gradient and its stored update. Negative values predict a decrease in the current batch loss, ignoring curvature and all other tensors.',
    pink,
  )
  add(
    'Updates',
    'radial',
    'Radial alignment',
    'Update vs. weight direction',
    `cosine(${x}, ${u})`,
    'Cosine of the update and the weights before the step. Positive values mean an outward component, negative values an inward component.',
  )

  add(
    'Gradients',
    'grad-rms',
    'Gradient RMS',
    'Typical gradient per entry',
    `rms(${g})`,
    'Root mean square of raw gradient entries for this matrix.',
    mint,
  )
  add(
    'Gradients',
    'grad-peak',
    'Peak gradient',
    'Largest absolute gradient',
    `max(abs(${g}))`,
    'Largest absolute gradient entry in this matrix.',
    mint,
  )
  add(
    'Gradients',
    'grad-density',
    'Gradient density',
    'Fraction of nonzero gradients',
    `fraction(${g})`,
    'Fraction of raw gradient entries that are nonzero.',
    mint,
  )
  add(
    'Gradients',
    'grad-peak-rms',
    'Gradient peak to RMS',
    'Outliers relative to typical size',
    `max(abs(${g})) / rms(${g})`,
    'Largest absolute gradient entry divided by gradient RMS. A large value can indicate a few dominant entries.',
    amber,
  )

  add(
    'Weights',
    'weight-condition',
    'Weight condition number',
    'Scaling before each update',
    `condition_number(${x})`,
    'κ₂ of the weight matrix before this update. A triangle marks rank deficiency. ' + cutoff,
    amber,
  )
  add(
    'Weights',
    'weight-rank',
    'Weight stable rank',
    'Spread of weight energy',
    `stable_rank(${x})`,
    'Squared Frobenius norm divided by the top squared singular value of the weights before this update.',
    mint,
  )
  add(
    'Weights',
    'weight-spectral',
    'Weight spectral norm',
    'Largest stretch by the weights',
    `max(singular_values(${x}))`,
    'Largest singular value of the weight matrix before this update.',
  )
  add(
    'Weights',
    'weight-rms',
    'Weight RMS',
    'Typical weight magnitude',
    `rms(${x})`,
    'Root mean square of weight entries before this update.',
  )
  add(
    'Weights',
    'weight-mean',
    'Weight mean',
    'Signed average across entries',
    `mean(${x})`,
    'Mean of the weight entries before this update. Opposite signs can cancel.',
  )
  add(
    'Weights',
    'weight-std',
    'Weight deviation',
    'Spread around the mean',
    `std(${x})`,
    'Population standard deviation of the weight entries before this update.',
  )
  add(
    'Weights',
    'weight-zero',
    'Zero weights',
    'Share of entries equal to zero',
    `100 * (1 - fraction(${x}))`,
    'Percentage of weight entries stored as exactly zero before this update.',
    amber,
  )

  add(
    'Precision',
    'proposal-norm',
    'Proposed update norm',
    'Optimizer step before storage',
    `norm(${proposal})`,
    'Frobenius norm of the change proposed by the optimizer in WASM before storage rounding.',
  )
  add(
    'Precision',
    'rounding',
    'Storage discrepancy',
    'Stored vs. proposed change',
    `norm(${u} - ${proposal}) / norm(${proposal})`,
    '‖ΔW − proposal‖ / ‖proposal‖. Includes rounding, master weight effects and any differences between GPU execution and WASM replay.',
    amber,
  )
  add(
    'Precision',
    'sub-ulp',
    'Sub-ULP proposals',
    'Changes below storage spacing',
    `100 * mean((abs(${proposal}) > 0) * (abs(${proposal}) < ulp(${x}))) / fraction(${proposal})`,
    'Percentage of nonzero proposed changes smaller than one unit in the last place at the current stored weight. This does not guarantee a stalled update.',
    amber,
  )
  add(
    'Precision',
    'storage-alignment',
    'Storage alignment',
    'Direction after rounding',
    `cosine(${proposal}, ${u})`,
    'Cosine between the WASM optimizer proposal and the stored update. Close to 1 means the direction was preserved.',
    mint,
  )
  return plots
}

export function useUpdatePanels(
  g: Graph,
  r: Run,
  other: Run | undefined,
  cursor: Cursor,
  choices: Choices,
) {
  const matrices = useMemo(() => g.params.filter((p) => !/^b\d+$/.test(p.name)), [g])
  const [selected, choose] = useState('')
  const p =
    matrices.find((m) => symbolFor(m) === selected) ??
    matrices.find((m) => m.rows === m.cols && m.rows > 1) ??
    matrices[0]
  const x = p ? symbolFor(p) : ''
  const matched = useMemo(
    () => (other && compile(other.c).params.some((m) => symbolFor(m) === x) ? other : undefined),
    [other, x],
  )
  // Only request visible traces. The worker shares a single decomposition
  // per tensor and sample across all selected spectral metrics.
  const { plots, metrics } = useMemo(() => {
    const metrics: Metric[] = []
    const plots = (x ? diagnostics(x) : []).map((plot) => {
      const index = metrics.length
      if (visible(plot, choices)) {
        metrics.push({ name: plot.title, expr: plot.expr })
        if (plot.gradient && !matched) metrics.push({ name: plot.title, expr: plot.gradient })
      }
      return { ...plot, index }
    })
    return { plots, metrics }
  }, [x, matched, choices])
  const cost = p ? Math.min(p.rows, p.cols) * p.rows * p.cols : 0
  const samples = Math.max(4, Math.min(50, Math.floor(8e6 / Math.max(1, cost))))
  const stride = Math.max(1, Math.ceil(Math.max(last(r), matched ? last(matched) : 0) / samples))
  const trace = useTrace(r, metrics, stride, true, true)
  const ref = useTrace(matched, metrics, stride, true, true)
  if (!p) return []
  const matrix = matrices.map(symbolFor)
  const detail = ` ${x} · ${p.rows} × ${p.cols}. At step t, ΔW is the stored change from t−1 to t. Weights and raw gradients are evaluated at t−1. Sampled after training about every ${stride} step${stride === 1 ? '' : 's'}. Consecutive checkpoints give exact changes. Missing steps and gradients replay in WASM and can differ from WebGPU.`
  return plots.map((plot) => {
    if (!visible(plot, choices)) return { ...plot, content: null }
    const { id, title, index, color, info, gradient } = plot
    const line = (source: Trace | undefined, i: number, name: string, color: string, dash = false) => ({
      name,
      color,
      dash,
      ys: source?.data[i]?.ys ?? [],
    })
    const series = [line(trace, index, matched ? runName(r.id) : gradient ? 'ΔW' : x, color)]
    if (matched) series.push(line(ref, index, runName(matched.id), purple, true))
    else if (gradient) series.push(line(trace, index + 1, '∇W', purple, true))
    const error =
      trace?.error ||
      trace?.data[index]?.error ||
      (gradient && !matched && trace?.data[index + 1]?.error) ||
      ref?.error ||
      ref?.data[index]?.error
    const percent = Math.min(trace?.percent ?? 0, matched ? (ref?.percent ?? 0) : 100)
    const status = error
      ? 'Unavailable'
      : !r.done && !r.cancelled
        ? 'After training'
        : !r.states.length || last(r) < 1
          ? 'No updates'
          : percent < 100
            ? 'Computing ' + Math.floor(percent) + '%'
            : other && !matched
              ? 'No match'
              : undefined
    return {
      ...plot,
      content: (
        <Plot
          {...cursor}
          title={title}
          info={
            info +
            detail +
            (matched && gradient ? ' Comparing stored updates across runs.' : '') +
            (error ? ' ' + error : '')
          }
          series={series}
          initialLog={id === 'condition' || id === 'weight-condition'}
          emptyLabel={status}
          annotation={status && <span className="subtle">{status}</span>}
          action={<Pick label={title + ' matrix'} value={x} set={choose} options={matrix} />}
        />
      ),
    }
  })
}
