import { type Config, master } from './config'
// op numbers match engine/src/graph.rs
export const ops = [
  'Input',
  'Parameter',
  'MatMul',
  'Add',
  'Multiply',
  'Tanh',
  'ReLU',
  'Sigmoid',
  'SiLU',
  'Sin',
  'Identity',
  'Layer norm',
  'Softmax',
  'Scaled QKᵀ',
  'Attention × V',
  'Mean pool',
  '1D patches',
  'Logit BCE',
  'Square',
  'Mean',
  'Negate',
  'Exp',
  'Log',
]
export interface Tensor {
  id: number
  name: string
  op: number
  from: number[]
  rows: number
  cols: number
  layer: number
  offset: number
}
export function compile(c: Config) {
  const nodes: Tensor[] = [],
    params: Tensor[] = []
  let count = 0,
    layer = 0
  function emit(name: string, op: number, rows: number, cols: number, ...sources: Tensor[]) {
    if (!Number.isInteger(cols) || cols < 1 || cols > 16384 || nodes.length > 300)
      throw Error('Invalid tensor shape or graph too large')
    const node = {
      id: nodes.length,
      name,
      op,
      rows,
      cols,
      from: sources.map((x) => x.id),
      layer,
      offset: count,
    }
    if (op === 1) {
      params.push(node)
      count += rows * cols
    }
    nodes.push(node)
    return node
  }
  const unary = (op: number, a: Tensor, name = ops[op]) => emit(name, op, a.rows, a.cols, a)
  function binary(op: number, a: Tensor, b: Tensor) {
    if (a.rows !== b.rows || a.cols !== b.cols) throw Error(ops[op] + ' expects matching shapes')
    return emit(ops[op], op, a.rows, a.cols, a, b)
  }
  function dense(x: Tensor, width: number, name = 'Dense ' + (layer + 1)) {
    layer++
    const w = emit('W' + layer, 1, x.cols, width)
    const mm = emit(name, 2, x.rows, width, x, w)
    const b = emit('b' + layer, 1, 1, width)
    return emit('Bias ' + layer, 3, x.rows, width, mm, b)
  }
  function activate(x: Tensor) {
    return unary(ops.indexOf(c.activation), x)
  }
  const x = emit('Features', 0, 1, 2),
    target = emit('Labels', 0, 1, 1)
  const env = new Map<string, Tensor>([['x', x]])
  function parse(expr: string) {
    const tokens = expr.match(/[a-zA-Z_]\w*|\d+|[^\s]/g) ?? []
    let at = 0
    function eat(k: string) {
      if (tokens[at++] !== k) throw Error('Expected ' + k + ' in ' + expr)
    }
    function rec(depth: number): Tensor {
      if (depth > 40) throw Error('Expression nesting exceeds 40')
      const token = tokens[at++],
        ref = env.get(token)
      if (ref) return ref
      eat('(')
      const a = rec(depth + 1)
      let z: Tensor
      if (token === 'dense') {
        eat(',')
        const w = Number(tokens[at++])
        if (w > 4096) throw Error('Maximum layer width is 4096')
        z = dense(a, w)
      } else if (token === 'add' || token === 'mul') {
        eat(',')
        z = binary(token === 'add' ? 3 : 4, a, rec(depth + 1))
      } else {
        const u = ['tanh', 'relu', 'sigmoid', 'silu', 'sin', 'identity', 'norm', 'softmax'].indexOf(
          token,
        )
        const op =
          u >= 0 ? 5 + u : ({ neg: 20, square: 18, exp: 21, log: 22 } as Record<string, number>)[token]
        if (!Number.isInteger(op)) throw Error('Unknown function ' + token)
        z = unary(op, a)
      }
      eat(')')
      return z
    }
    const out = rec(0)
    if (at !== tokens.length) throw Error('Unexpected token ' + tokens[at])
    return out
  }
  let h = x
  if (c.model === 'Custom') {
    for (const line of c.graph
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean)) {
      const parts = line.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/)
      if (!parts || env.has(parts[1]) || parts[1] === 'y')
        throw Error('Invalid or repeated name in ' + line)
      const node = parse(parts[2])
      env.set(parts[1], node)
      if (node !== x) node.name = parts[1]
    }
    if (!env.has('out')) throw Error('End the model with out = dense(…, 1)')
    h = env.get('out')!
  } else {
    if (c.model === 'CNN' || c.model === 'Transformer') h = emit('2 tokens', 10, 2, 1, x)
    if (c.model === 'Transformer') {
      // Each coordinate is a separate token with a learned positional embedding.
      h = dense(h, c.width, 'Embedding')
      h = emit('Position', 3, 2, c.width, h, emit('Position table', 1, 2, c.width))
    }
    for (let i = 0; i < c.depth && c.model !== 'Linear'; i++) {
      const prev = h
      if (c.model === 'Transformer') {
        const n = unary(11, h),
          q = dense(n, c.width, 'Query'),
          k = dense(n, c.width, 'Key'),
          v = dense(n, c.width, 'Value')
        const probs = unary(12, emit('Scaled QKᵀ', 13, 2, 2, q, k))
        const mixed = emit('Attention', 14, 2, c.width, probs, v)
        const res = binary(3, prev, dense(mixed, c.width, 'Projection'))
        h = binary(
          3,
          res,
          dense(activate(dense(unary(11, res), 2 * c.width, 'Expand')), c.width, 'Contract'),
        )
      } else {
        if (c.model === 'CNN') h = emit('1D patches', 16, 2, h.cols * 3, h)
        h = dense(h, c.width)
        if (c.model !== 'Deep linear') h = activate(h)
        if (c.model === 'Residual' && i > 0) h = binary(3, h, prev)
      }
    }
    if (h.rows > 1) h = emit('Token mean', 15, 1, h.cols, h)
    h = dense(h, 1, 'Readout')
  }
  if (h.rows !== 1 || h.cols !== 1 || !count)
    throw Error('Expected a scalar output with at least one trainable layer')
  const output = h.id
  h.name = 'Logits'
  env.set('out', h)
  env.set('y', target)
  const cost =
    c.loss === 'Custom'
      ? parse(c.objective)
      : c.loss === 'MSE'
        ? unary(18, binary(3, unary(7, h), unary(20, target)))
        : binary(17, h, target)
  if (cost.cols !== 1 || cost.rows !== 1) throw Error('Objective must return one value per example')
  emit('Mean loss', 19, 1, 1, cost)
  const batch = Math.max(512, c.size),
    scalar = c.precision === 'FP64' ? 8 : 4
  const floats = nodes.reduce(
    (t, node) => t + node.rows * node.cols * (node.op === 1 ? 4 : node.op === 19 ? 2 : 2 * batch),
    0,
  )
  const bytes = (floats + (master(c.precision) ? count : 0)) * scalar
  const probeScalar = c.probeFormat === 'Same' ? scalar : c.probeFormat === 'FP64' ? 8 : 4
  const probeBytes = c.probe
    ? floats * probeScalar * (probeScalar === scalar ? 2 : 3) + count * 8 * (c.iters + 3)
    : 0
  const traceBytes = count * scalar * (master(c.precision) ? 4 : 3) * (c.steps + 1)
  if (bytes + probeBytes > 1250e6)
    throw Error('Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.')
  if (c.record === 'Full' && traceBytes > 256e6)
    throw Error('Full history exceeds 256 MB. Choose checkpoints or replay.')
  return { nodes, params, count, output, layers: layer, bytes, traceBytes, probeBytes }
}
export type Graph = ReturnType<typeof compile>
export function customUpdate(expr: string) {
  // A small, closed arithmetic language. Never execute source as JavaScript.
  const ts = expr.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|[^\s]/gi) ?? []
  if (ts.length > 100) throw Error('Update expression too long')
  let i = 0
  type F = (a: Record<string, number>) => number
  function parse(min = 0): F {
    const token = ts[i++]
    let f: F
    if (token === '(') {
      f = parse()
      if (ts[i++] !== ')') throw Error('Missing )')
    } else if (token === '-') {
      const g = parse(3)
      f = (x) => -g(x)
    } else if (['lr', 'g', 'w', 'm', 'decay', 't', 'beta'].includes(token)) {
      f = (x) => x[token]
    } else if (Number.isFinite(Number(token))) f = () => Number(token)
    else throw Error('Expected lr, g, w, m, decay, beta, t or number')
    while (i < ts.length) {
      const op = ts[i],
        p = ['+', '-'].includes(op) ? 1 : ['*', '/'].includes(op) ? 2 : 0
      if (p <= min) break
      i++
      const left = f,
        right = parse(p)
      f = (x) =>
        op === '+'
          ? left(x) + right(x)
          : op === '-'
            ? left(x) - right(x)
            : op === '*'
              ? left(x) * right(x)
              : left(x) / right(x)
    }
    return f
  }
  const f = parse()
  if (i !== ts.length) throw Error('Unexpected token in update')
  return f
}
