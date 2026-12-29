import { Op, BufferKind } from './abi'
import type { Floats, Machine, State } from './engine'
import type { Tensor, Graph } from './graph'
import { batchIDs } from './data'
import { master, storedAs } from './config'

// Expressions are parsed into a bounded tree. Only these arithmetic operations,
// reductions and graph reads exist in the language.
type Expr = { key: string; args: Expr[] }
type Value = number | Floats
export const symbolFor = (p: Tensor) =>
  p.op === Op.PARAM && /^[WRb]\d+$/.test(p.name) ? p.name : 'T' + p.id
const unary = [
  'grad',
  'momentum',
  'second',
  'master',
  'update',
  'stored_update',
  'ulp',
  'abs',
  'norm',
  'rms',
  'mean',
  'sum',
  'min',
  'max',
  'std',
  'fraction',
  'singular_values',
  'condition_number',
  'stable_rank',
  'effective_rank',
  'numerical_rank',
]
const binary = ['cosine', 'at', 'samplegrad', 'quantile']
function requireThat(test: boolean, reason: string): asserts test {
  if (!test) throw Error(reason)
}
export function parseMetric(text: string, g: Graph) {
  const tokens = text.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z_]\w*|\S/gi) ?? []
  requireThat(tokens.length > 0 && tokens.length <= 100, 'Use 1 to 100 tokens per formula.')
  let i = 0
  const nodes = new Map(
    g.nodes.flatMap(
      (p) =>
        [
          [symbolFor(p), p],
          ['T' + p.id, p],
        ] as const,
    ),
  )
  function parse(min = 0): Expr {
    const key = tokens[i++]
    let result: Expr = { key, args: [] }
    if (key === '(') {
      result = parse()
      requireThat(tokens[i++] === ')', 'Missing )')
    } else if (key === '-') result = { key: 'neg', args: [parse(4)] }
    else if (tokens[i] === '(') {
      requireThat(
        unary.includes(key) || binary.includes(key) || key === 'edge',
        'Unknown function ' + key,
      )
      i++
      const count = key === 'edge' ? 3 : binary.includes(key) ? 2 : 1
      for (let j = 0; j < count; j++) {
        if (j > 0) requireThat(tokens[i++] === ',', key + ' needs ' + count + ' arguments')
        result.args.push(parse())
      }
      requireThat(tokens[i++] === ')', 'Expected ) after ' + key)
    } else
      requireThat(
        nodes.has(key) || Number.isFinite(Number(key)),
        'Expected a number or a tensor such as W1 or T2',
      )
    while (i < tokens.length) {
      const op = tokens[i],
        p = ['<', '>'].includes(op) ? 1 : ['+', '-'].includes(op) ? 2 : ['*', '/'].includes(op) ? 3 : 0
      if (p <= min) break
      i++
      result = { key: op, args: [result, parse(p)] }
    }
    return result
  }
  const tree = parse()
  requireThat(i === tokens.length, 'Unexpected token ' + tokens[i])
  return { tree, nodes }
}

function reduce(v: Floats, kind: string) {
  let sum = 0,
    sq = 0,
    lo = Infinity,
    hi = -Infinity
  for (const x of v) {
    sum += x
    sq += x * x
    lo = Math.min(lo, x)
    hi = Math.max(hi, x)
  }
  const mu = sum / v.length
  switch (kind) {
    case 'sum':
      return sum
    case 'max':
      return hi
    case 'min':
      return lo
    case 'std':
      return Math.sqrt(Math.max(0, sq / v.length - mu * mu))
    case 'norm':
      return Math.sqrt(sq)
    case 'rms':
      return Math.sqrt(sq / v.length)
    case 'fraction': {
      let hits = 0
      for (const x of v) if (x !== 0) hits++
      return hits / v.length
    }
    default:
      return mu
  }
}
function combine(a: Value, b: Value, f: (x: number, y: number) => number): Value {
  if (typeof a === 'number' && typeof b === 'number') return f(a, b)
  const n = typeof a === 'number' ? (b as Floats).length : a.length
  requireThat(typeof b === 'number' || n === b.length, 'Tensor lengths must agree.')
  const z = new Float64Array(n)
  for (let i = 0; i < n; i++)
    z[i] = f(typeof a === 'number' ? a : a[i], typeof b === 'number' ? b : b[i])
  return z
}
export function spacing(x: number, profile: string) {
  const fmt = storedAs(profile)
  if (fmt === 'INT8') return 1 / 127
  const [bits, emin] =
    fmt === 'BF16'
      ? [7, -126]
      : fmt === 'FP16'
        ? [10, -14]
        : fmt === 'FP8 E4M3'
          ? [3, -6]
          : fmt === 'FP8 E5M2'
            ? [2, -14]
            : fmt === 'FP64'
              ? [52, -1022]
              : [23, -126]
  return 2 ** (Math.max(emin, Math.floor(Math.log2(Math.abs(x)))) - bits)
}

// One-sided Jacobi SVD, rotating the smaller dimension. Work is bounded since
// these diagnostics may be requested on every recorded step.
export function spectrum(a: Floats, cols: number) {
  const rows = a.length / cols,
    n = Math.min(rows, cols),
    width = Math.max(rows, cols)
  requireThat(
    Number.isInteger(rows) && n <= 256 && n * n * width <= 2e7,
    'For a spectrum choose a smaller matrix (short side ≤256).',
  )
  // Rescale to avoid underflow/overflow in the Jacobi dot products.
  let scale = 0
  for (const x of a) scale = Math.max(scale, Math.abs(x))
  if (!Number.isFinite(scale)) return new Float64Array(n).fill(NaN)
  if (scale === 0) return new Float64Array(n)
  const y = new Float64Array(a.length)
  if (rows <= cols) y.set(a)
  else for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) y[j * width + i] = a[i * cols + j]
  for (let i = 0; i < y.length; i++) y[i] /= scale
  for (let iter = 0; iter < 32; iter++) {
    let changed = false
    for (let i = 0; i < n; i++)
      for (let j = 0; j < i; j++) {
        const p = i * width,
          q = j * width
        let s = 0,
          t = 0,
          d = 0
        for (let k = 0; k < width; k++) {
          const u = y[p + k],
            v = y[q + k]
          s += u * u
          t += v * v
          d += u * v
        }
        if (Math.abs(d) <= 1e-12 * Math.sqrt(s * t)) continue
        const tau = (t - s) / (2 * d),
          r = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(tau, 1)),
          c = 1 / Math.sqrt(1 + r * r)
        for (let k = 0; k < width; k++) {
          const u = y[p + k],
            v = y[q + k]
          y[p + k] = c * (u - r * v)
          y[q + k] = c * (v + r * u)
        }
        changed = true
      }
    if (!changed) break
  }
  const values = new Float64Array(n)
  for (let i = 0; i < n; i++) values[i] = scale * reduce(y.subarray(i * width, (i + 1) * width), 'norm')
  return values.sort().reverse()
}

// All three matrix summaries share the SVD already cached for singular_values.
// Numerical rank uses the precision of the decomposition (Float64). A nonzero
// rank-deficient matrix has infinite condition number. The zero matrix has no
// condition number or stable rank.
export function spectralMetric(kind: string, values: Floats, longSide: number) {
  const max = values[0]
  if (!Number.isFinite(max)) return NaN
  const tolerance = Number.EPSILON * longSide * max
  if (kind === 'numerical_rank') {
    let rank = 0
    for (const s of values) if (s > tolerance) rank++
    return rank
  }
  if (!max) return NaN
  if (kind === 'condition_number') {
    const min = values[values.length - 1]
    return min <= tolerance ? Infinity : max / min
  }
  if (kind === 'effective_rank') {
    // Entropy of the normalized singular values. Scale first so their sum
    // stays finite even for very large matrices.
    let total = 0,
      weightedLog = 0
    for (const s of values) {
      const w = s / max
      if (w > 0) {
        total += w
        weightedLog += w * Math.log(w)
      }
    }
    return total * Math.exp(-weightedLog / total)
  }
  let sum = 0
  for (const s of values) sum += (s / max) ** 2
  return sum
}

export function measurement(m: Machine, t: number, after?: State) {
  const { c, graph: g } = m
  const cache = new Map<string, Floats>()
  let proposed: Floats | undefined, stored: Floats | undefined
  function read(p: Tensor, kind: string, slot = 0): Floats {
    const tag = [p.id, kind, slot].join('/')
    const cached = cache.get(tag)
    if (cached) return cached
    const param = p.op === Op.PARAM
    let out: Floats
    if (kind === 'value' || kind === 'grad')
      out = m.view(p, kind === 'grad' ? BufferKind.Gradient : BufferKind.Value, c.batch).slice()
    else {
      requireThat(param, kind + ' needs a trainable weight or bias.')
      if (kind === 'samplegrad') {
        requireThat(
          Number.isInteger(slot) && slot >= 0 && slot < c.batch,
          'Choose a row in the minibatch.',
        )
        m.feed(m.train, [batchIDs(c, t)[slot]])
        m.w.run(1, g.nodes.length - 1, 1)
        out = m.view(p, BufferKind.Gradient).slice()
        m.grad(t)
      } else if (kind === 'stored_update' && after?.t === t + 1) {
        // Consecutive checkpoints give the actual change, including GPU
        // arithmetic, stochastic rounding and master-weight storage.
        const current = m.view(p)
        out = Float64Array.from(current, (v, i) => after.buf[p.offset + i] - v)
      } else if (kind === 'update' || kind === 'stored_update') {
        if (!proposed || !stored) {
          const current = m.state(t)
          m.w.capture(1)
          m.update(t)
          const ptr = m.w.capture(0)
          proposed = new m.Array(m.w.memory.buffer, ptr, g.count).slice()
          stored = new Float64Array(g.count)
          for (const param of g.params) {
            const values = m.view(param)
            for (let j = 0; j < values.length; j++) {
              const index = param.offset + j
              stored[index] = values[j] - current.buf[index]
            }
          }
          m.load(current)
        }
        out = (kind === 'update' ? proposed : stored).subarray(p.offset, p.offset + p.rows * p.cols)
      } else {
        if (kind === 'master')
          requireThat(master(c.precision), 'Choose a precision profile with FP32 master weights.')
        if (kind === 'momentum')
          requireThat(
            ['SGD', 'AdamW', 'Custom'].includes(c.optimizer),
            'No momentum for this optimizer.',
          )
        if (kind === 'second')
          requireThat(
            ['AdamW', 'RMSProp', 'AdaGrad'].includes(c.optimizer),
            'No second moment for this optimizer.',
          )
        out = m
          .view(
            p,
            kind === 'master'
              ? BufferKind.Master
              : kind === 'momentum'
                ? BufferKind.Momentum
                : BufferKind.SecondMoment,
          )
          .slice()
      }
    }
    cache.set(tag, out)
    return out
  }
  return function evaluate({ tree, nodes }: ReturnType<typeof parseMetric>) {
    function scalar(v: Value) {
      requireThat(typeof v === 'number', 'Reduce a tensor with norm, mean, max or at before plotting.')
      return v
    }
    function vector(v: Value) {
      requireThat(typeof v !== 'number', 'Expected a tensor.')
      return v
    }
    function visit({ key, args }: Expr): Value {
      if (!args.length) return nodes.has(key) ? read(nodes.get(key)!, 'value') : Number(key)
      const p = nodes.get(args[0].key)
      if (
        [
          'grad',
          'momentum',
          'master',
          'second',
          'update',
          'stored_update',
          'samplegrad',
          'edge',
        ].includes(key)
      ) {
        requireThat(!!p, key + ' expects a tensor name.')
        if (key === 'edge') {
          const next = scalar(visit(args[1])),
            slot = scalar(visit(args[2]))
          requireThat(
            Number.isInteger(next) && Number.isInteger(slot) && g.nodes[next]?.from[slot] === p.id,
            'Invalid consumer or edge index.',
          )
          const ptr = m.w.edge(next, slot, c.batch)
          return new m.Array(
            m.w.memory.buffer,
            ptr,
            m.view(p, BufferKind.Gradient, c.batch).length,
          ).slice()
        }
        return read(p, key, args.length === 2 ? scalar(visit(args[1])) : 0)
      }
      const a = visit(args[0])
      if (
        [
          'singular_values',
          'condition_number',
          'stable_rank',
          'effective_rank',
          'numerical_rank',
        ].includes(key)
      ) {
        const src = p ?? nodes.get(args[0].args[0]?.key)
        requireThat(!!src, 'Use a tensor, gradient or update for ' + key + '.')
        const id = 'svd' + JSON.stringify(args[0])
        if (!cache.has(id)) cache.set(id, spectrum(vector(a), src.cols))
        const values = cache.get(id)!
        if (key === 'singular_values') return values
        return spectralMetric(key, values, vector(a).length / values.length)
      }
      if (key === 'abs' || key === 'neg' || key === 'ulp')
        return combine(a, 0, (x) =>
          key === 'abs' ? Math.abs(x) : key === 'neg' ? -x : spacing(x, c.precision),
        )
      if (args.length === 1) return reduce(vector(a), key)
      const b = visit(args[1])
      if (key === 'at' || key === 'quantile') {
        const x = vector(a),
          j = scalar(b)
        if (key === 'quantile') {
          requireThat(j >= 0 && j <= 1, 'Quantile must be in [0, 1].')
          const sortKey = 'sort' + JSON.stringify(args[0])
          if (!cache.has(sortKey)) cache.set(sortKey, x.slice().sort())
          const sorted = cache.get(sortKey)!,
            pos = (x.length - 1) * j,
            weight = pos % 1
          return sorted[Math.floor(pos)] * (1 - weight) + sorted[Math.ceil(pos)] * weight
        }
        requireThat(Number.isInteger(j) && j >= 0 && j < x.length, 'Tensor index out of bounds.')
        return x[j]
      }
      if (key === 'cosine') {
        const x = vector(a),
          y = vector(b)
        requireThat(x.length === y.length, 'Cosine needs equal lengths.')
        let d = 0
        for (let j = 0; j < x.length; j++) d += x[j] * y[j]
        return d / (reduce(x, 'norm') * reduce(y, 'norm'))
      }
      return combine(a, b, (x, y) =>
        key === '+'
          ? x + y
          : key === '-'
            ? x - y
            : key === '*'
              ? x * y
              : key === '/'
                ? x / y
                : key === '<'
                  ? +(x < y)
                  : +(x > y),
      )
    }
    const result = scalar(visit(tree))
    if (['condition_number', 'stable_rank', 'effective_rank'].includes(tree.key)) return result
    return Number.isFinite(result) ? result : undefined
  }
}
