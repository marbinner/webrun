import { analyze } from './stability'
import { type Axes, type Config, type Field, base, expand, full, pilot, limits } from './config'
import { validate } from './graph'
import { type Run, makeRun } from './run'

export const scores = [
  'Validation loss',
  'Training loss',
  'Accuracy',
  'Gradient norm',
  'Hessian λmax',
  'Stalled updates',
  'Failure rate',
  'Peak edge ratio',
  'Near edge (%)',
  'First 10% rise',
  'Absolute forecast error',
  'Paired Δ loss',
] as const
export type Score = (typeof scores)[number]
export const axesText = (axes: Axes) =>
  Object.fromEntries(Object.entries(axes).map(([k, v]) => [k, v.join(', ')]))
export const parsed = (axes: Record<string, string>) =>
  Object.fromEntries(
    Object.entries(axes).map(([k, v]) => [
      k,
      v.split(',').map((x) => {
        if (!x.trim()) throw Error('Enter values for ' + k)
        return typeof base[k as Field] === 'string' ? x.trim() : Number(x.trim())
      }),
    ]),
  ) as Axes

function value(r: Run, score: string) {
  const m = r.rows.at(-1)
  if (!r.done || r.error) return
  if (score === 'Failure rate') return Number(r.divergent)
  if (r.divergent || !m) return
  switch (score) {
    case 'Training loss':
      return m.loss
    case 'Accuracy':
      return m.acc
    case 'Gradient norm':
      return m.grad
    case 'Hessian λmax':
      return m.lambda
    case 'Peak edge ratio': {
      const s = analyze(r)
      return s.peak == null ? undefined : s.ratios[s.peak]
    }
    case 'Near edge (%)': {
      const fraction = analyze(r).near
      return fraction == null ? undefined : 100 * fraction
    }
    case 'First 10% rise':
      return analyze(r).event
    case 'Absolute forecast error': {
      const err = analyze(r).error
      return err == null ? undefined : Math.abs(err)
    }
    case 'Stalled updates':
      return m.stalled
    default:
      return m.val
  }
}
// Configs never change after launch. Pair keys can be shared across every
// sweep refresh without serializing the full graph and optimizer each time.
const pairKeys = new WeakMap<Config, string>()
function pairKey(c: Config) {
  let key = pairKeys.get(c)
  if (!key) {
    const { precision: _, ...other } = c
    key = JSON.stringify(other)
    pairKeys.set(c, key)
  }
  return key
}

export function summarize(rs: Run[], score: string, profile: string) {
  const vals: number[] = []
  let incompletePairs = 0,
    failedPairs = 0
  if (score === 'Paired Δ loss') {
    const pairs = new Map<string, Record<string, Run>>()
    for (const r of rs) {
      if (r.c.precision !== profile && r.c.precision !== 'FP32') continue
      const key = pairKey(r.c)
      const entry = pairs.get(key) ?? {}
      entry[r.c.precision] = r
      pairs.set(key, entry)
    }
    for (const pair of pairs.values()) {
      if (Object.values(pair).some((r) => r.divergent || r.error)) {
        failedPairs++
        continue
      }
      const a = pair.FP32 && value(pair.FP32, 'Validation loss')
      const b = pair[profile] && value(pair[profile], 'Validation loss')
      if (a == null || b == null || !Number.isFinite(a) || !Number.isFinite(b)) incompletePairs++
      else vals.push(b - a)
    }
  } else {
    for (const r of rs) {
      const sample = value(r, score)
      if (sample != null && Number.isFinite(sample)) vals.push(sample)
    }
  }
  vals.sort((a, b) => a - b)
  const n = vals.length
  return {
    median:
      n === 0
        ? undefined
        : score === 'Failure rate'
          ? vals.reduce((v, a) => v + a, 0) / n
          : (vals[Math.floor((n - 1) / 2)] + vals[Math.floor(n / 2)]) / 2,
    n,
    incompletePairs,
    failedPairs,
    min: vals[0],
    max: vals.at(-1),
    done: rs.filter((r) => r.done).length,
    failed: rs.filter((r) => r.divergent).length,
  }
}

// Configs are already range-checked by expand. Recompile once per graph shape,
// including any custom expressions, and retain only scalar estimates.
export function estimateSweep(configs: Config[]) {
  const shapes = new Map<string, { layers: number; stateBytes: number }>()
  let peak = 0,
    values = 0,
    bytes = 0
  for (const c of configs) {
    const key = JSON.stringify([
      c.dataset,
      c.resolution,
      c.timing,
      c.timing === 'Monitor' && [
        c.batch,
        c.momentum,
        c.decay,
        c.schedule,
        c.gradFormat,
        c.actFormat,
        c.backend,
      ],
      c.model,
      c.width,
      c.depth,
      c.size,
      c.activation,
      c.precision,
      !!c.probe,
      c.iters,
      c.probeFormat,
      c.loss,
      c.optimizer,
      c.graph,
      c.objective,
      c.update,
    ])
    let shape = shapes.get(key)
    if (!shape) {
      const g = validate({ ...c, record: 'Replay' })
      shape = { layers: g.layers, stateBytes: g.stateBytes }
      shapes.set(key, shape)
      peak = Math.max(peak, g.bytes + g.probeBytes)
    }
    values += c.steps * (shape.layers + (c.timing === 'Monitor' ? 15 : 12))
    bytes += 2 * shape.stateBytes
    if (values > limits.sweepValues)
      throw Error('This history is too large. Reduce steps or split the sweep.')
  }
  return { peak, keep: bytes <= limits.sweepCheckpoints }
}

const fullAxes = Object.entries(full) as [Field, (string | number)[]][]
const fullCount = fullAxes.reduce((n, [, axis]) => n * axis.length, 1)

function isFullStudy(configs: Config[]) {
  return (
    configs.length === fullCount &&
    configs.every((c) => fullAxes.every(([key, axis]) => axis.includes(c[key])))
  )
}

// Keep display IDs stable while dispatching incomplete pilot trials first.
// Cached trials never occupy slots in the priority batch.
export function planSweep(configs: Config[], previous: Run[]) {
  const cached = new Map(
    previous
      .filter((r) => r.done && !r.error && !r.legacy && !r.cancelled)
      .map((r) => [JSON.stringify(r.c), r]),
  )
  const priority = new Set(
    isFullStudy(configs) ? expand(configs[0], pilot).map((c) => JSON.stringify(c)) : [],
  )
  const first: Run[] = [],
    rest: Run[] = []
  const group = configs.map((c, i) => {
    const key = JSON.stringify(c)
    const hit = cached.get(key)
    if (hit) return { ...hit, id: i + 1 }
    const run = makeRun(i + 1, c)
    if (priority.has(key)) first.push(run)
    else rest.push(run)
    return run
  })
  return { group, order: first.concat(rest), priorityCount: first.length }
}
