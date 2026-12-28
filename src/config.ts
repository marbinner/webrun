import { imageNames } from './images'
import { activationOps, optimizerCodes, storageCodes } from './abi'

// Memory limits use decimal bytes, matching the units in the settings and sweep editors.
export const limits = {
  graph: 1250e6,
  fullHistory: 256e6,
  autoHistory: 32e6,
  checkpoints: 64e6,
  sweepCheckpoints: 64e6,
  recentHistory: 450e6,
  recentRuns: 40,
  gpuProbe: 110e6,
  sweepValues: 25e6,
} as const

export const synthetic = ['Moons', 'Circles', 'Spirals', 'XOR', 'Teacher']
export const datasets = [...synthetic, ...imageNames]
export const models = ['MLP', 'Residual', 'Linear', 'Deep linear', 'CNN', 'RNN', 'Transformer', 'Custom']
export const acts = Object.keys(activationOps)
export const optims = Object.keys(optimizerCodes)
const narrowFormats = Object.keys(storageCodes)
export const formats = [...narrowFormats, 'FP64']
// Storage and update policy form one sweep axis, avoiding invalid combinations.
export const profiles = [
  ...formats,
  'BF16 + master',
  'BF16 stochastic',
  'FP16 + master',
  'FP8 E4M3 + master',
  'FP8 E5M2 + master',
]
export const master = (p: string) => p.endsWith(' + master')
export const storedAs = (p: string) => p.replace(/( \+ master| stochastic)$/, '')
export function storageFormat(profile: string) {
  const format = storedAs(profile)
  // FP64 selects a separate WASM engine and does not round after each operation.
  if (format === 'FP64') return storageCodes.FP32
  if (!Object.hasOwn(storageCodes, format)) throw Error('Unknown storage format ' + format)
  return storageCodes[format as keyof typeof storageCodes]
}
export function precisionInfo(p: string) {
  if (p === 'FP64') return 'FP64 arithmetic and storage in WASM.'
  if (p === 'FP32') return 'FP32 arithmetic, optimizer state and parameters.'
  return (
    (master(p)
      ? 'Accumulate updates in FP32. Round a copy to ' +
        storedAs(p) +
        ' for each forward and backward pass.'
      : p === 'BF16 stochastic'
        ? 'Round each weight to a neighboring BF16 value with probability proportional to distance. The seed fixes the rounding stream.'
        : 'Round weights directly to ' + p + ' after every update.') +
    ' Arithmetic and optimizer state stay in FP32.'
  )
}
export const registry = {
  timing: { title: 'Spike detector', options: ['Off', 'Monitor'] },
  resolution: { title: 'Image size', options: ['Quarter', 'Half', 'Native'] },
  dataset: { title: 'Dataset', options: datasets },
  model: { title: 'Architecture', options: models },
  width: { title: 'Width', min: 1, max: 4096, int: true },
  depth: { title: 'Hidden layers', min: 1, max: 32, int: true },
  activation: { title: 'Activation', options: acts },
  optimizer: { title: 'Optimizer', options: optims },
  lr: { title: 'Learning rate', min: 1e-8, max: 100 },
  momentum: { title: 'Momentum', min: 0, max: 0.99999 },
  steps: { title: 'Steps', min: 1, max: 10000, int: true },
  batch: { title: 'Batch size', min: 1, max: 4096, int: true },
  seed: { title: 'Seed', min: 0, max: 99999999, int: true },
  precision: { title: 'Precision', options: profiles },
  decay: { title: 'Weight decay', min: 0, max: 1 },
  noise: { title: 'Noise', min: 0, max: 1 },
  size: { title: 'Training samples', min: 16, max: 4096, int: true },
  dataSeed: { title: 'Data seed', min: 0, max: 99999999, int: true },
  init: { title: 'Initialization', options: ['Xavier', 'He', 'Normal'] },
  scale: { title: 'Init scale', min: 0.001, max: 10 },
  loss: { title: 'Objective', options: ['Cross-entropy', 'MSE', 'Half-squared', 'Custom'] },
  schedule: { title: 'Schedule', options: ['Constant', 'Cosine', 'Linear'] },
  backend: { title: 'Device', options: ['Auto', 'WASM', 'WebGPU'] },
  record: { title: 'Recording', options: ['Auto', 'Full', 'Checkpoints', 'Replay'] },
  probe: { title: 'Hessian every', min: 0, max: 10000, int: true },
  iters: { title: 'Lanczos iterations', min: 2, max: 24, int: true },
  probeSize: { title: 'Probe samples', min: 0, max: 4096, int: true },
  valid: { title: 'Validate every', min: 1, max: 10000, int: true },
  actFormat: { title: 'Activation storage', options: narrowFormats },
  gradFormat: { title: 'Adjoint storage', options: narrowFormats },
  probeFormat: { title: 'Probe arithmetic', options: ['Same', 'FP32', 'FP64'] },
}
export type Field = keyof typeof registry
export const base = {
  dataset: 'Moons',
  resolution: 'Half',
  timing: 'Off',
  model: 'MLP',
  width: 32,
  depth: 2,
  activation: 'Tanh',
  optimizer: 'AdamW',
  lr: 0.012,
  momentum: 0.9,
  steps: 300,
  batch: 64,
  seed: 7,
  precision: 'FP32',
  decay: 0,
  noise: 0.14,
  size: 512,
  dataSeed: 17,
  init: 'Xavier',
  scale: 1,
  loss: 'Cross-entropy',
  schedule: 'Constant',
  backend: 'Auto',
  record: 'Auto',
  probe: 25,
  iters: 8,
  probeSize: 128,
  valid: 10,
  actFormat: 'FP32',
  gradFormat: 'FP32',
  probeFormat: 'Same',
  graph: 'h1 = tanh(dense(x, 32))\nh2 = tanh(dense(h1, 32))\nout = dense(h2, 1)',
  objective: 'square(add(sigmoid(out), neg(y)))',
  update: 'lr * (g + decay * w)',
}
export type Config = typeof base
export function withDataset(c: Config, dataset: string): Config {
  const image = imageNames.includes(dataset)
  const tenOutputs = base.graph.replace('dense(h2, 1)', 'dense(h2, 10)')
  const graph = [base.graph, tenOutputs].includes(c.graph) ? (image ? tenOutputs : base.graph) : c.graph
  const loss = !image && c.loss === 'Half-squared' ? 'Cross-entropy' : c.loss
  return { ...c, dataset, graph, loss }
}
export function checked(o: unknown): Config {
  if (!o || typeof o !== 'object' || Array.isArray(o)) throw Error('Expected an experiment object')
  const c = { ...base, ...o }
  for (const k of Object.keys(c) as (keyof Config)[]) {
    if (!Object.hasOwn(base, k)) throw Error('Unknown field ' + k)
    const v = c[k],
      d = registry[k as Field]
    if (!d) {
      if (typeof v !== 'string' || v.length > 8000) throw Error('Invalid ' + k)
      continue
    }
    if ('options' in d) {
      if (!d.options.includes(v as string)) throw Error('Invalid ' + d.title)
    } else if (
      typeof v !== 'number' ||
      !Number.isFinite(v) ||
      v < d.min ||
      v > d.max ||
      ('int' in d && !Number.isInteger(v))
    )
      throw Error(`${d.title} must be ${d.min}–${d.max}${'int' in d ? ' (integer)' : ''}`)
  }
  if (c.precision === 'FP64' && (c.actFormat !== 'FP32' || c.gradFormat !== 'FP32'))
    throw Error('FP64 uses full precision throughout. Reset the activation and adjoint overrides.')
  if (c.batch > c.size) throw Error('Batch size exceeds training set')
  if (c.probe && c.probeSize > c.size)
    throw Error('Probe samples exceed training set. Set 0 for full data.')
  return c
}
export function lrAt(c: Config, t: number) {
  let p = t / c.steps
  return (
    c.lr *
    (c.schedule === 'Cosine' ? (1 + Math.cos(Math.PI * p)) / 2 : c.schedule === 'Linear' ? 1 - p : 1)
  )
}
export type Axes = Partial<Record<Field, (string | number)[]>>
export const mini: Axes = { width: [8, 16, 32], lr: [0.01, 0.05, 0.2, 0.5], seed: [1, 2] }
export const pilot: Axes = {
  dataset: datasets.slice(0, 3),
  width: [8, 256],
  depth: [2, 4],
  lr: [0.001, 1],
  momentum: [0],
  seed: [1],
  precision: ['FP32', 'BF16'],
}
export const roundingStudy: Axes = {
  width: [8, 32],
  lr: [0.001, 0.1],
  seed: [1, 2],
  precision: ['FP32', 'BF16', 'BF16 + master', 'BF16 stochastic', 'FP8 E4M3 + master'],
}
export const full: Axes = {
  ...pilot,
  width: [8, 32, 128, 256],
  lr: Array.from({ length: 6 }, (_, i) => 0.001 * Math.pow(1000, i / 5)),
  momentum: [0, 0.9],
  seed: [1, 2, 3, 4],
}
export const study = {
  ...base,
  optimizer: 'SGD',
  momentum: 0,
  steps: 250,
  valid: 25,
  probe: 50,
  probeSize: 0,
}
export function expand(c: Config, axes: Axes) {
  let queue = [c]
  for (const [k, vals] of Object.entries(axes)) {
    if (
      !Object.hasOwn(registry, k) ||
      !Array.isArray(vals) ||
      !vals.length ||
      new Set(vals).size !== vals.length
    )
      throw Error('Invalid sweep axis ' + k)
    if (queue.length * vals.length > 10000) throw Error('Limit a queue to 10,000 runs')
    queue = queue.flatMap((row) => vals.map((v) => ({ ...row, [k]: v })))
  }
  return queue.map(checked)
}
