export const datasets = ['Moons', 'Circles', 'Spirals', 'XOR', 'Teacher']
export const models = ['MLP', 'Residual', 'Linear', 'Deep linear', 'CNN', 'Transformer', 'Custom']
export const acts = ['Tanh', 'ReLU', 'SiLU', 'Sigmoid', 'Sin', 'Identity']
export const optims = ['SGD', 'AdamW', 'RMSProp', 'AdaGrad', 'Custom']
export const formats = ['FP32', 'BF16', 'FP16', 'FP8 E4M3', 'FP8 E5M2', 'INT8', 'FP64']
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
export const storageFormat = (p: string) => Math.max(0, formats.slice(0, -1).indexOf(storedAs(p)))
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
  dataset: { title: 'Dataset', options: datasets },
  model: { title: 'Architecture', options: models },
  width: { title: 'Width', min: 1, max: 4096, int: true },
  depth: { title: 'Hidden layers', min: 1, max: 16, int: true },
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
  loss: { title: 'Objective', options: ['Cross-entropy', 'MSE', 'Custom'] },
  schedule: { title: 'Schedule', options: ['Constant', 'Cosine', 'Linear'] },
  backend: { title: 'Device', options: ['Auto', 'WASM', 'WebGPU'] },
  record: { title: 'Recording', options: ['Auto', 'Full', 'Checkpoints', 'Replay'] },
  probe: { title: 'Hessian every', min: 0, max: 10000, int: true },
  iters: { title: 'Lanczos iterations', min: 2, max: 24, int: true },
  probeSize: { title: 'Probe samples', min: 0, max: 4096, int: true },
  valid: { title: 'Validate every', min: 1, max: 10000, int: true },
  actFormat: { title: 'Activation storage', options: formats.slice(0, -1) },
  gradFormat: { title: 'Adjoint storage', options: formats.slice(0, -1) },
  probeFormat: { title: 'Probe arithmetic', options: ['Same', 'FP32', 'FP64'] },
}
export type Field = keyof typeof registry
export const base = {
  dataset: 'Moons',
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
export function rng(seed: number) {
  let a = seed | 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
export type Point = [number, number, number]
export function data(c: Config, valid = false): Point[] {
  const u = rng(c.dataSeed + (valid ? 79219 : 0)),
    gauss = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u())
  const result: Point[] = []
  for (let i = 0; i < c.size; i++) {
    let l = i % 2,
      s = l ? 1 : -1,
      x = 0,
      y = 0,
      t = u(),
      a = t * Math.PI
    if (c.dataset === 'Moons') {
      x = (Math.cos(a) - 0.5) * s
      y = (Math.sin(a) - 0.25) * s * 1.35
    }
    if (c.dataset === 'Circles') {
      const r = l ? 1.36 : 0.65
      x = Math.cos(a * 2) * r
      y = Math.sin(a * 2) * r
    }
    if (c.dataset === 'Spirals') {
      a = t * 1.45 * Math.PI + l * Math.PI
      x = Math.cos(a) * (0.12 + 1.5 * t)
      y = Math.sin(a) * (0.12 + 1.5 * t)
    }
    if (c.dataset === 'XOR' || c.dataset === 'Teacher') {
      x = 3.2 * t - 1.6
      y = 3.2 * u() - 1.6
      const score =
        c.dataset === 'XOR'
          ? x * y
          : Math.tanh(3 * x - 2 * y) + Math.tanh(-4 * x - y + 1.1) + Math.tanh(4 * y - 0.7)
      l = Number(score > 0)
    }
    result.push([x + gauss() * c.noise, y + gauss() * c.noise, l])
  }
  return result
}
// Each machine reuses a shuffled permutation for every minibatch in its epoch.
// Rebuild it from the seed when scrubbing across epoch boundaries.
const shuffles = new WeakMap<Config, { epoch: number; order: number[] }>()
export function batchIDs(c: Config, step: number) {
  // Seed streams depend only on epoch and run, never on scheduling or probes.
  const first = c.batch * step,
    ids: number[] = []
  let epoch = Math.floor(first / c.size),
    offset = first % c.size
  while (ids.length < c.batch) {
    let cached = shuffles.get(c)
    if (!cached || cached.epoch !== epoch) {
      const order = Array.from({ length: c.size }, (_, i) => i)
      const rand = rng(c.seed + 1337 + Math.imul(epoch, 0x9e3779b9))
      if (c.batch !== c.size)
        for (let i = c.size - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1))
          ;[order[i], order[j]] = [order[j], order[i]]
        }
      cached = { epoch, order }
      shuffles.set(c, cached)
    }
    ids.push(...cached.order.slice(offset, offset + c.batch - ids.length))
    offset = 0
    epoch++
  }
  return ids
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
export const fmt = (x: number | undefined, digits = 4) =>
  x == null || !Number.isFinite(x)
    ? '—'
    : x !== 0 && (Math.abs(x) < 10 ** -digits || Math.abs(x) >= 1e5)
      ? x.toExponential(2)
      : (+x.toFixed(digits)).toString()
export const compact = (x: number) =>
  Math.abs(x) >= 1000000
    ? fmt(x / 1e6, 2) + 'M'
    : Math.abs(x) >= 10000
      ? fmt(x / 1000, 1) + 'k'
      : x.toLocaleString('en-US')
