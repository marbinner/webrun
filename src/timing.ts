import { rng } from './data'
import { BufferKind } from './abi'
import type { Machine, Row, State } from './engine'
import type { Config } from './config'

export const horizon = 32
export const shifts = [-4, -2, 2, 4]
export const cancellation = 'Cancel vs half step'
export const methods = [
  'One parameter',
  'Dense',
  'Matched control',
  'Current gain',
  'Fixed gain 1.5',
  cancellation,
]
export type Request = number | 'Cancel' | 'Half step'
export const canMonitor = (c: Config) =>
  c.optimizer === 'SGD' &&
  c.batch === c.size &&
  !c.momentum &&
  !c.decay &&
  c.schedule === 'Constant' &&
  ['FP32', 'FP64'].includes(c.precision) &&
  c.actFormat === 'FP32' &&
  c.gradFormat === 'FP32'
export function crossing(losses: number[], minimum = Infinity, percent = 10) {
  for (let i = 0; i < losses.length; i++) {
    const x = losses[i]
    minimum = Math.min(minimum, x)
    if (x >= (1 + percent / 100) * minimum) return i
  }
}
export function growth(g: number, b: number, j: number) {
  return j * g + (b * j * (j + 1)) / 2
}
export function forecast(
  k: number,
  lr: number,
  loss: number,
  lagLoss: number,
  minimum: number,
  q: number,
  r: number,
  prev: number,
) {
  const a0 = q * ((2 * r) / (1 + r)) ** 4
  const b = Math.max(0, Math.min(0.03, Math.log(r / prev)))
  const g = Math.log(r) + (4 * b) / (1 + r)
  const a = a0 * Math.exp((10 * b) / (1 + r) ** 2)
  const slope = Math.max(-0.15, Math.min(0, Math.log(loss / lagLoss) / 4))
  function predict(amplitude: number, gain: number, acceleration: number) {
    const background = loss - ((1 + Math.exp(gain)) * amplitude ** 2) / (2 * lr)
    const values = [loss]
    for (let j = 1; j <= horizon; j++) {
      const power = amplitude ** 2 * Math.exp(2 * growth(gain, acceleration, j))
      values.push(
        background * Math.exp(slope * j) +
          ((1 + Math.exp(gain + (j + 1) * acceleration)) * power) / (2 * lr),
      )
    }
    return { values, offset: crossing(values, minimum) }
  }
  return {
    k,
    r,
    a,
    b,
    g,
    slope,
    minimum,
    changing: predict(a, g, b),
    constant: predict(a0, Math.log(r), 0),
  }
}
export type Alarm = ReturnType<typeof forecast> & {
  index: number
  tensor: string
  local: number
  loading: number
}
export type Reading = { r: number; cos: number; fraction: number; alarm?: Alarm }

export type MonitorState = {
  updates: Float64Array[]
  q: Float64Array
  norm: number
  previous?: Reading
  losses: number[]
  minimum: number
}
// Before consuming the gradient at K, q contains only updates through K−1.
// Retain the signed vector only for the first qualifying alarm.
export class Detector {
  private updates: Float64Array[]
  private q: Float64Array
  private norm = 0
  private previous?: Reading
  private losses: number[] = []
  private minimum = Infinity
  private stopped = false
  constructor(count: number, resume?: MonitorState, minimum = Infinity) {
    this.updates = resume?.updates ?? Array.from({ length: 4 }, () => new Float64Array(count))
    this.q = resume?.q ?? new Float64Array(count)
    this.norm = resume?.norm ?? 0
    this.previous = resume?.previous
    this.losses = resume?.losses ?? []
    this.minimum = resume?.minimum ?? minimum
  }
  // Move the rolling window into the terminal checkpoint only. It contains
  // the nominal update at the boundary, so resume skips the duplicate row.
  checkpoint(): MonitorState | undefined {
    if (this.stopped) return
    const { updates, q, norm, previous, losses, minimum } = this
    return { updates, q, norm, previous, losses, minimum }
  }
  observe(m: Machine, row: Row) {
    if (this.stopped) return
    const { t: k, loss } = row
    this.minimum = Math.min(this.minimum, loss)
    if (!(loss > 0) || loss >= 1.1 * this.minimum || !Number.isFinite(loss)) {
      this.stopped = true
      return
    }
    const lr = m.c.lr
    if (this.losses.length === 4) {
      const [a, b, c, d] = this.updates
      let sum = 0,
        dot = 0,
        index = 0
      for (let i = 0; i < this.q.length; i++) {
        const x = (d[i] - 3 * c[i] + 3 * b[i] - a[i]) / 16
        sum += x * x
        dot += x * this.q[i]
        this.q[i] = x
        if (Math.abs(x) > Math.abs(this.q[index])) index = i
      }
      const norm = Math.sqrt(sum)
      const prev = this.previous
      if (norm > 0 && this.norm > 0) {
        const r = norm / this.norm,
          cos = dot / (norm * this.norm)
        const a0 = norm * ((2 * r) / (1 + r)) ** 4
        const fraction = ((1 + r) * a0 ** 2) / (2 * lr * loss)
        const sample: Reading = { r, cos, fraction }
        row.signal = this.previous = sample
        if (
          k >= 12 &&
          r > 1.08 &&
          cos < -0.85 &&
          prev &&
          prev.cos < -0.5 &&
          fraction >= 1e-7 &&
          fraction <= 1e-2
        ) {
          const p = m.graph.params.findLast((p) => p.offset <= index)!
          sample.alarm = {
            ...forecast(k, lr, loss, this.losses[0], this.minimum, norm, r, prev.r),
            index,
            tensor: p.name,
            local: index - p.offset,
            loading: this.q[index] / norm,
          }
          this.stopped = true
          for (let i = 0; i < this.q.length; i++) this.q[i] /= norm
          return this.q
        }
      } else this.previous = undefined
      this.norm = norm
    }
    if (this.losses.length === 4) this.losses.shift()
    this.losses.push(loss)
    const u = this.updates.shift()!
    for (const p of m.graph.params) {
      const grad = m.view(p, BufferKind.Gradient)
      for (let i = 0; i < grad.length; i++) u[p.offset + i] = -lr * grad[i]
    }
    this.updates.push(u)
  }
}

export function intervention(a: Alarm, shift: number, method: string) {
  const j = a.changing.offset
  if (j === undefined || j + shift < 1) return
  const gain =
    method === 'Current gain'
      ? a.r ** -shift
      : method === 'Fixed gain 1.5'
        ? 1.5 ** -shift
        : Math.exp(growth(a.g, a.b, j) - growth(a.g, a.b, j + shift))
  return (gain - 1) * a.a
}

// Observe on the fixed data, but optionally replace a fraction of one
// gradient row in the update. All branches use identical independent draws.
function disturb(m: Machine, alpha: number, random: () => number) {
  if (!alpha || !('rows' in m.train)) return
  const n = m.train.length,
    old = Math.floor(random() * n),
    fresh = n + Math.floor(random() * (m.train.rows.length - n))
  const grads = () => m.graph.params.map((p) => m.view(p, BufferKind.Gradient))
  const baseline = grads().map((g) => g.slice())
  function single(id: number) {
    m.feed(m.train, [id])
    m.w.run(1, m.graph.nodes.length - 1, 1)
    return grads()
  }
  const removed = single(old).map((g) => g.slice())
  single(fresh).forEach((g, i) => {
    for (let j = 0; j < g.length; j++) g[j] = baseline[i][j] + (alpha * (g[j] - removed[i][j])) / n
  })
}

export function branches(m: Machine, at: State, a: Alarm, method: string, alpha = 0) {
  const v = at.direction!
  const param = m.graph.params.find((p) => p.name === a.tensor)!
  let index = a.index
  if (method === 'Matched control') {
    const indices = Array.from({ length: param.rows * param.cols }, (_, i) => param.offset + i)
    const sorted = indices.filter((i) => i !== index).sort((i, j) => Math.abs(v[i]) - Math.abs(v[j]))
    if (!sorted.length)
      throw Error('This tensor contains only one coordinate. Choose a different control.')
    index = sorted[Math.floor(sorted.length / 2)]
  }
  const requests: Request[] = method === cancellation ? [0, 'Cancel', 'Half step'] : [0, ...shifts]
  return requests.map((shift) => {
    const delta =
      shift === 'Cancel'
        ? -a.a
        : shift === 'Half step' || shift === 0
          ? 0
          : intervention(a, shift, method)
    if (delta === undefined) return { shift }
    m.load(at)
    const random = rng(m.c.seed + 9427)
    const edit = delta / a.loading
    const dense = method === 'Dense' || shift === 'Cancel'
    if (dense) {
      for (const p of m.graph.params) {
        const w = m.view(p)
        for (let i = 0; i < w.length; i++) w[i] += delta * v[p.offset + i]
      }
    } else
      m.view(param)[index - param.offset] +=
        method === 'Matched control' ? Math.sign(delta) * (v[index] < 0 ? -1 : 1) * Math.abs(edit) : edit
    const losses: number[] = []
    for (let j = 0; j <= horizon; j++) {
      const loss = m.grad(at.t + j)
      if (!Number.isFinite(loss)) break
      losses.push(loss)
      if (j < horizon) {
        disturb(m, alpha, random)
        m.update(at.t + j, shift === 'Half step' && !j ? 0.5 : 1)
      }
    }
    return {
      shift,
      losses,
      offset: crossing(losses, a.minimum),
      peak: Math.max(...losses),
      norm: Math.abs(dense ? delta : edit),
      local: dense || !delta ? undefined : index - param.offset,
    }
  })
}
export type Branches = ReturnType<typeof branches>
