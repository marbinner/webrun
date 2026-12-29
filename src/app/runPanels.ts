import type { Row } from '../engine'
import { lrAt } from '../config'
import { amber, mint, purple, blue, pink, type Series } from '../plots'
import { last, configAt, runName, type Run } from '../run'
import { visible, type PanelChoice, type Choices } from './PanelPicker'

type Signal = (m: Row, run: Run, index: number) => number | undefined
const rate: Signal = (m, q) =>
  m.t < (q.cancelled ? last(q) : q.c.steps) ? lrAt(configAt(q, m.t), m.t) : undefined

// These curves come directly from recorded rows, including sparse validation
// and curvature probes. Stateful reductions get a fresh accumulator per run.
export function runPanels(r: Run, other: Run | undefined, choices: Choices) {
  const panels: (PanelChoice & { info: string; series: Series[] })[] = []
  const probe = !!(r.c.probe || other?.c.probe)
  function add(
    group: PanelChoice['group'],
    id: string,
    title: string,
    summary: string,
    label: string,
    info: string,
    read: Signal,
    color: string,
    reduce?: (a: number, b: number) => number,
  ) {
    const panel = { group, id, title, summary, defaultOn: group === 'Overview' }
    const series: Series[] = []
    function line(q: Run) {
      let best: number | undefined
      const ys: Series['ys'] = []
      q.rows.forEach((m, i) => {
        const value = read(m, q, i)
        if (value == null) return
        best = reduce && best !== undefined ? reduce(best, value) : value
        ys[m.t] = best
      })
      return {
        name: other ? runName(q.id) : label,
        ys,
        color: q === r ? color : color === purple ? mint : purple,
        dash: q !== r,
      }
    }
    if (visible(panel, choices)) {
      series.push(line(r))
      if (other) series.push(line(other))
    }
    panels.push({ ...panel, info, series })
  }
  add(
    'Overview',
    'accuracy',
    'Validation accuracy',
    'Correct on held-out data',
    'Correct (%)',
    'Percentage of held-out examples classified correctly.',
    (m) => (m.acc == null ? undefined : 100 * m.acc),
    mint,
  )
  add(
    probe ? 'Training' : 'Overview',
    'weight',
    'Parameter norm',
    'All stored weights and biases',
    '‖θ‖₂',
    'L2 norm of all stored weights and biases, including any rounding.',
    (m) => m.weight,
    purple,
  )
  add(
    'Training',
    'rate',
    'Learning rate',
    'Schedule across training phases',
    'η',
    'Rate used for the update starting at this step. The last point is the last applied rate.',
    rate,
    blue,
  )
  add(
    'Training',
    'loss-change',
    'Loss change',
    'Difference from the last batch',
    'Δ loss',
    'Training loss minus the preceding step’s loss. Changes in minibatch composition can affect this difference.',
    (m, q, i) => (i ? m.loss - q.rows[i - 1].loss : undefined),
    pink,
  )
  add(
    'Training',
    'best-loss',
    'Best training loss',
    'Lowest batch loss so far',
    'Minimum',
    'Running minimum across training batches. A low value may reflect an easier batch.',
    (m) => m.loss,
    purple,
    Math.min,
  )
  add(
    'Training',
    'volatility',
    'Loss volatility',
    'Spread over the last 10 steps',
    'Std. dev.',
    'Population standard deviation of the most recent ten training losses, using all available steps at the start.',
    (_, q, i) => {
      const start = Math.max(0, i - 9)
      let mean = 0,
        sum = 0
      for (let j = start; j <= i; j++) {
        const delta = q.rows[j].loss - mean
        mean += delta / (j - start + 1)
        sum += delta * (q.rows[j].loss - mean)
      }
      return Math.sqrt(Math.max(0, sum / (i - start + 1)))
    },
    amber,
  )
  add(
    'Training',
    'weight-change',
    'Parameter growth',
    'Norm change from initialization',
    'Change (%)',
    'Percentage change in parameter norm relative to the first recorded norm. A negative value means the norm has shrunk.',
    (m, q) =>
      q.rows[0].weight && m.weight != null ? 100 * (m.weight / q.rows[0].weight - 1) : undefined,
    blue,
  )

  add(
    'Validation',
    'validation-loss',
    'Validation loss',
    'Held-out objective only',
    'Loss',
    'Loss on held-out data at each validation step. Compare overlays the validation losses of both runs.',
    (m) => m.val,
    mint,
  )
  add(
    'Validation',
    'gap',
    'Validation gap',
    'Held-out minus batch loss',
    'Gap',
    'Validation loss minus training loss on the batch at the same step. Minibatch composition can make this noisy.',
    (m) => (m.val == null ? undefined : m.val - m.loss),
    pink,
  )
  add(
    'Validation',
    'best-validation',
    'Best validation loss',
    'Lowest held-out loss so far',
    'Minimum',
    'Running minimum over completed validation measurements.',
    (m) => m.val,
    mint,
    Math.min,
  )
  add(
    'Validation',
    'best-accuracy',
    'Best accuracy',
    'Peak held-out accuracy so far',
    'Best (%)',
    'Highest percentage of correct predictions among completed validation measurements.',
    (m) => (m.acc == null ? undefined : 100 * m.acc),
    blue,
    Math.max,
  )
  add(
    'Validation',
    'error',
    'Validation error',
    'Incorrect predictions',
    'Wrong (%)',
    'Percentage of held-out examples classified incorrectly.',
    (m) => (m.acc == null ? undefined : 100 * (1 - m.acc)),
    amber,
  )

  add(
    'Gradients',
    'ratio',
    'Relative gradient',
    'Global gradient vs. parameters',
    '‖g‖₂ / ‖θ‖₂',
    'Global raw gradient norm divided by the parameter norm. Zero denominators are skipped.',
    (m) => (m.weight ? m.grad / m.weight : undefined),
    mint,
  )
  add(
    'Gradients',
    'layer-share',
    'Largest layer share',
    'Gradient energy in one layer',
    'Share (%)',
    'Percentage of total squared gradient norm contributed by the layer with the largest gradient norm.',
    (m) => (m.grad ? 100 * (Math.max(...m.layers) / m.grad) ** 2 : undefined),
    blue,
  )
  add(
    'Gradients',
    'layer-ratio',
    'Layer imbalance',
    'Largest vs. smallest layer norm',
    'Max / min',
    'Ratio of the largest to the smallest layer gradient norm, including biases. A zero minimum gives ∞ if another layer is active.',
    (m) => (m.grad ? Math.max(...m.layers) / Math.min(...m.layers) : undefined),
    amber,
  )
  add(
    'Gradients',
    'layer-flow',
    'Gradient flow',
    'First vs. last layer norm',
    'First / last',
    'First layer gradient norm divided by last layer gradient norm. Includes biases and depends on layer sizes.',
    (m) => m.layers[0] / m.layers[m.layers.length - 1],
    mint,
  )
  add(
    'Gradients',
    'sgd-step',
    'Plain SGD step size',
    'Learning rate × gradient norm',
    'η‖g‖₂',
    'Size of a hypothetical plain SGD step at the current learning rate, ignoring momentum, adaptation, decay and storage rounding.',
    (m, q, i) => {
      const lr = rate(m, q, i)
      return lr == null ? undefined : lr * m.grad
    },
    blue,
  )

  add(
    'Precision',
    'stalled',
    'Stalled updates',
    'Nonzero proposals lost in storage',
    'Unchanged (%)',
    'Share of nonzero changes that left the stored parameter unchanged on the preceding update. Master weights may still move.',
    (m) => (m.t ? 100 * m.stalled : undefined),
    amber,
  )
  if (probe) {
    add(
      'Curvature',
      'residual',
      'Lanczos residual',
      'Quality of the eigenpair estimate',
      'Residual',
      'Residual norm of the leading Ritz pair. A smaller value indicates a better resolved eigenpair.',
      (m) => m.residual,
      pink,
    )
    add(
      'Curvature',
      'iterations',
      'Lanczos iterations',
      'Work per curvature probe',
      'Iterations',
      'Number of Lanczos iterations used for each Hessian eigenvalue estimate.',
      (m) => m.iters,
      blue,
    )
    add(
      'Curvature',
      'scaled-curvature',
      'Scaled curvature',
      'Learning rate × eigenvalue',
      'ηλmax',
      'Product of the rate for the next update and the largest estimated Hessian eigenvalue. The stability threshold of 2 applies to plain SGD on a fixed positive quadratic.',
      (m, q, i) => {
        const lr = rate(m, q, i)
        return lr == null || m.lambda == null ? undefined : lr * m.lambda
      },
      amber,
    )
  }
  return panels
}
