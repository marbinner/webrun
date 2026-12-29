import { canMonitor } from './timing'
import { imageShape, validationSize } from './images'
import { type Config, master, checked, registry, limits } from './config'
import { Op, ops, activationOps, checkpointBlocks, nonlinear } from './abi'
import { activationCoefficients, type Coefficients } from './activationProfiles'

const activations = Object.entries(activationOps).map(([name, op]): [string, Op] => [
  op === Op.BAND ? 'band' : name.toLowerCase().replaceAll(' ', '_'),
  op,
])
const functions: [string, Op][] = [
  ['norm', Op.NORM],
  ['softmax', Op.SOFTMAX],
  ['square', Op.SQUARE],
  ['neg', Op.NEG],
  ['exp', Op.EXP],
  ['log', Op.LOG],
]
const unaryOps = new Map([...activations, ...functions])
export const graphOperations = [
  'dense',
  ...activations.map(([name]) => name),
  'add',
  'mul',
  ...functions.map(([name]) => name),
]

export interface Tensor {
  id: number
  name: string
  op: Op
  from: number[]
  rows: number
  cols: number
  layer: number
  offset: number
  rowIndex?: number
  coefficients?: Coefficients
}
// The memory estimator must use the same tensor capacity as the WASM allocator.
export const batchCapacity = (c: Config) => c.size

export function compile(c: Config) {
  if (c.timing === 'Monitor' && (!canMonitor(c) || c.backend === 'WebGPU'))
    throw Error(
      'Spike timing needs fixed full-batch SGD, constant rate, no momentum or decay, FP32 or FP64, and Auto or WASM. Turn it off in Recording for other settings.',
    )
  const nodes: Tensor[] = [],
    params: Tensor[] = []
  let count = 0,
    layer = 0,
    maxNodes = 300
  function emit(name: string, op: Op, rows: number, cols: number, ...sources: Tensor[]): Tensor {
    if (!Number.isInteger(cols) || cols < 1 || cols > 16384 || nodes.length > maxNodes)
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
    if (op === Op.PARAM) {
      params.push(node)
      count += rows * cols
    }
    nodes.push(node)
    return node
  }
  const unary = (op: Op, a: Tensor, name = ops[op]) => emit(name, op, a.rows, a.cols, a)
  function binary(op: Op, a: Tensor, b: Tensor) {
    if (a.rows !== b.rows || a.cols !== b.cols) throw Error(ops[op] + ' expects matching shapes')
    return emit(ops[op], op, a.rows, a.cols, a, b)
  }
  function dense(x: Tensor, width: number, name = 'Dense ' + (layer + 1)) {
    layer++
    const w = emit('W' + layer, Op.PARAM, x.cols, width)
    const mm = emit(name, Op.MM, x.rows, width, x, w)
    const b = emit('b' + layer, Op.PARAM, 1, width)
    return emit('Bias ' + layer, Op.ADD, x.rows, width, mm, b)
  }
  function activate(x: Tensor) {
    return unary(activationOps[c.activation as keyof typeof activationOps], x)
  }
  const image = imageShape(c)
  const outputs = image ? 10 : 1
  const x = emit('Features', Op.INPUT, 1, image?.features ?? 2),
    target = emit('Labels', Op.INPUT, 1, outputs)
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
        if (w > registry.width.max) throw Error('Maximum layer width is ' + registry.width.max)
        z = dense(a, w)
      } else if (token === 'add' || token === 'mul') {
        eat(',')
        z = binary(token === 'add' ? Op.ADD : Op.MUL, a, rec(depth + 1))
      } else {
        const op = unaryOps.get(token)
        if (op === undefined) throw Error('Unknown function ' + token)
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
    if (!env.has('out')) throw Error('End the model with out = dense(…, ' + outputs + ')')
    h = env.get('out')!
  } else if (c.model === 'RNN') {
    const steps = image?.side ?? 2
    // Account for row slices, three parameters per layer and up to five
    // operations per step. The ordinary budget still limits custom objectives.
    maxNodes += steps + c.depth * (3 + 5 * steps)
    let frames = Array.from({ length: steps }, (_, i) => {
      const row = emit('Input ' + (i + 1), Op.ROW, 1, x.cols / steps, x)
      row.rowIndex = i
      return row
    })
    // Unroll the sequence with one set of parameters per layer. Reverse mode
    // accumulates every time step's contribution into the same W, b and R.
    for (let i = 0; i < c.depth; i++) {
      layer++
      const w = emit('W' + layer, Op.PARAM, frames[0].cols, c.width)
      const b = emit('b' + layer, Op.PARAM, 1, c.width)
      const recurrent = emit('R' + layer, Op.PARAM, c.width, c.width)
      let prev: Tensor | undefined
      frames = frames.map((input, t) => {
        const xw = emit('Project input', Op.MM, 1, c.width, input, w)
        let z = emit('Bias ' + layer, Op.ADD, 1, c.width, xw, b)
        // The initial state h[0] is zero.
        if (prev) z = binary(Op.ADD, z, emit('Recurrence', Op.MM, 1, c.width, prev, recurrent))
        const state = activate(z)
        state.name = 'h' + layer + '[' + (t + 1) + ']'
        prev = state
        return state
      })
    }
    h = dense(frames.at(-1)!, outputs, 'Readout')
  } else {
    if (c.model === 'CNN' || c.model === 'Transformer')
      h = emit(
        image ? 'Image rows' : '2 tokens',
        Op.ID,
        image?.side ?? 2,
        image ? image.side * image.channels : 1,
        x,
      )
    if (c.model === 'Transformer') {
      // Each coordinate is a separate token with a learned positional embedding.
      h = dense(h, c.width, 'Embedding')
      h = emit('Position', Op.ADD, h.rows, c.width, h, emit('Position table', Op.PARAM, h.rows, c.width))
    }
    for (let i = 0; i < c.depth && c.model !== 'Linear'; i++) {
      const prev = h
      if (c.model === 'Transformer') {
        const n = unary(Op.NORM, h),
          q = dense(n, c.width, 'Query'),
          k = dense(n, c.width, 'Key'),
          v = dense(n, c.width, 'Value')
        const probs = unary(Op.SOFTMAX, emit('Scaled QKᵀ', Op.SCORES, h.rows, h.rows, q, k))
        const mixed = emit('Attention', Op.MIX, h.rows, c.width, probs, v)
        const res = binary(Op.ADD, prev, dense(mixed, c.width, 'Projection'))
        h = binary(
          Op.ADD,
          res,
          dense(activate(dense(unary(Op.NORM, res), 2 * c.width, 'Expand')), c.width, 'Contract'),
        )
      } else {
        if (c.model === 'CNN') h = emit('1D patches', Op.PATCH, h.rows, h.cols * 3, h)
        h = dense(h, c.width)
        if (c.model !== 'Deep linear') h = activate(h)
        if (c.model === 'Residual' && i > 0) h = binary(Op.ADD, h, prev)
      }
    }
    if (h.rows > 1) h = emit('Token mean', Op.POOL, 1, h.cols, h)
    h = dense(h, outputs, 'Readout')
  }
  if (h.rows !== 1 || h.cols !== outputs || !count)
    throw Error('Expected ' + outputs + ' output logit(s) and at least one trainable layer')
  const output = h.id
  h.name = 'Logits'
  env.set('out', h)
  env.set('y', target)
  const objectiveStart = nodes.length
  let cost: Tensor
  if (c.loss === 'Half-squared') {
    if (!image) throw Error('Half-squared loss requires an image dataset.')
    cost = emit('Half-squared error', Op.HALF_SQUARED, 1, 1, h, target)
  } else if (c.loss === 'Custom') cost = parse(c.objective)
  else if (c.loss === 'MSE')
    cost = unary(
      Op.SQUARE,
      binary(Op.ADD, unary(image ? Op.SOFTMAX : Op.SIGMOID, h), unary(Op.NEG, target)),
    )
  else cost = image ? emit('Cross-entropy', Op.CE, 1, 1, h, target) : binary(Op.BCE, h, target)
  if (image && cost.cols === outputs && cost.rows === 1)
    cost = emit('Class mean', Op.POOL, 1, 1, emit('Per class', Op.ID, outputs, 1, cost))
  if (cost.cols !== 1 || cost.rows !== 1) throw Error('Objective must return one value per example')
  emit('Mean loss', Op.MEAN, 1, 1, cost)
  // In custom graphs, count hidden activations along the longest path to
  // the logits. Parallel branches, unused nodes and the loss don't add depth.
  let activationDepth = c.depth
  if (c.model === 'Custom') {
    const depths: number[] = []
    for (const p of nodes.slice(0, output))
      depths[p.id] = Math.max(0, ...p.from.map((id) => depths[id])) + Number(nonlinear.has(p.op))
    activationDepth = Math.max(1, ...nodes[output].from.map((id) => depths[id]))
  }
  for (const p of nodes) {
    const coeffs = activationCoefficients(p.op, activationDepth)
    if (coeffs) p.coefficients = coeffs
  }
  const batch = batchCapacity(c),
    scalar = c.precision === 'FP64' ? 8 : 4
  const floats = nodes.reduce(
    (t, node) =>
      t + node.rows * node.cols * (node.op === Op.PARAM ? 4 : node.op === Op.MEAN ? 2 : 2 * batch),
    0,
  )
  const dataBytes = image
    ? 5100 * image.original ** 2 * image.channels +
      (c.size + validationSize(c) + (c.timing === 'Monitor' ? 40 : 0)) * image.features * scalar
    : 0
  const bytes =
    dataBytes +
    (floats + (master(c.precision) ? count : 0)) * scalar +
    (c.timing === 'Monitor' ? count * (40 + 3 * scalar) : 0)
  const probeScalar = c.probeFormat === 'Same' ? scalar : c.probeFormat === 'FP64' ? 8 : 4
  const probeBytes = c.probe
    ? floats * probeScalar * (probeScalar === scalar ? 2 : 3) + count * 8 * (c.iters + 3)
    : 0
  const stateBytes = count * scalar * checkpointBlocks(master(c.precision)).length
  const traceBytes = stateBytes * (c.steps + 1)
  if (bytes + probeBytes > limits.graph)
    throw Error('Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.')
  if (c.record === 'Full' && traceBytes > limits.fullHistory)
    throw Error('Full history exceeds 256 MB. Choose checkpoints or replay.')
  return {
    nodes,
    params,
    count,
    output,
    objectiveStart,
    layers: layer,
    bytes,
    stateBytes,
    traceBytes,
    probeBytes,
  }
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

export function validate(input: unknown) {
  const c = checked(input)
  if (c.optimizer === 'Custom') customUpdate(c.update)
  return compile(c)
}
