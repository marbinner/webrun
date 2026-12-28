import type { Profile } from './execution'
import {
  type Config,
  formats,
  master,
  storageFormat,
  data,
  rng,
  batchIDs,
  optims,
  lrAt,
  type Point,
} from './config'
import { type Graph, type Tensor, compile, customUpdate } from './graph'
interface Wasm {
  memory: WebAssembly.Memory
  reset(wide: number, act: number, grad: number): void
  node(op: number, a: number, b: number, rows: number, cols: number, n: number): void
  ptr(i: number, kind: number): number
  run(n: number, end: number, back: number): number
  precision(mode: number, seed: number): void
  scratch(n: number): number
  ritz(n: number): number
  capture(enabled: number): number
  step(opt: number, lr: number, beta: number, decay: number, t: number, fmt: number): number
  round_weights(fmt: number): void
  sumsq(i: number, kind: number, n: number): number
  edge(i: number, side: number, n: number): number
  curvature(n: number, iters: number): number
}
let module: Promise<WebAssembly.Module>
export type Floats = Float32Array | Float64Array
export type State = { t: number; buf: Floats }
export type Row = {
  t: number
  loss: number
  grad: number
  layers: number[]
  stalled: number
  weight?: number
  val?: number
  acc?: number
  lambda?: number
  residual?: number
  iters?: number
  probePath?: string
}
export type View = {
  t: number
  surface?: Float32Array
  side: number
  loss: number
  ids: number[]
  node: number
  v: Floats
  g: Floats
  master?: Floats
  operands?: Floats[]
  m?: Floats
  s?: Floats
  edges: { id: number; side: number; value: Floats }[]
  stats: { v: number; g: number }[]
  from: number
  source: string
}
export async function machine(c: Config) {
  module ??= fetch(self.location.origin + import.meta.env.BASE_URL + 'engine.wasm').then(async (r) => {
    if (!r.ok) throw Error('Missing engine.wasm. Run npm run wasm.')
    return WebAssembly.compile(await r.arrayBuffer())
  })
  const w = (await WebAssembly.instantiate(await module)).exports as unknown as Wasm
  return new Machine(c, w)
}
export function init(c: Config, graph: Graph) {
  const V = c.precision === 'FP64' ? Float64Array : Float32Array
  const buf = new V(graph.count * (master(c.precision) ? 4 : 3)),
    random = rng(c.seed)
  for (const p of graph.params) {
    if (p.name.startsWith('b')) continue
    const bound = c.scale * Math.sqrt(6 / (p.rows + (c.init === 'Xavier' ? p.cols : 0)))
    for (let j = 0; j < p.rows * p.cols; j++) {
      buf[p.offset + j] =
        c.init === 'Normal'
          ? c.scale *
            Math.sqrt((-2 * Math.log(1 - random())) / p.rows) *
            Math.cos(2 * Math.PI * random())
          : (random() * 2 - 1) * bound
    }
  }
  return { t: 0, buf }
}
export function interval(c: Config, g: Graph) {
  if (c.record === 'Full') return 1
  if (c.record === 'Replay') return c.steps
  const size = g.traceBytes / (c.steps + 1)
  return c.record === 'Auto' && g.traceBytes < 32e6
    ? 1
    : Math.max(10, Math.ceil(c.steps / Math.max(1, Math.floor(64e6 / size) - 1)))
}
export class Machine {
  graph: Graph
  train: Point[]
  test: Point[]
  Array: typeof Float32Array | typeof Float64Array
  format: number
  kinds: number[]
  custom?: ReturnType<typeof customUpdate>
  probeEngine?: Machine
  constructor(
    public c: Config,
    public w: Wasm,
  ) {
    this.graph = compile(c)
    this.Array = c.precision === 'FP64' ? Float64Array : Float32Array
    this.format = storageFormat(c.precision)
    this.kinds = master(c.precision) ? [0, 2, 3, 4] : [0, 2, 3]
    this.train = data(c)
    this.test = data(c, true)
    if (c.optimizer === 'Custom') this.custom = customUpdate(c.update)
    w.reset(+(this.Array === Float64Array), formats.indexOf(c.actFormat), formats.indexOf(c.gradFormat))
    w.precision(master(c.precision) ? 1 : c.precision === 'BF16 stochastic' ? 2 : 0, c.seed)
    for (const p of this.graph.nodes)
      w.node(p.op, p.from[0] ?? 0, p.from[1] ?? 0, p.rows, p.cols, Math.max(512, c.size))
    this.load(init(c, this.graph))
    w.round_weights(this.format)
  }
  view(p: Tensor, k = 0, n = 1) {
    return new this.Array(
      this.w.memory.buffer,
      this.w.ptr(p.id, k),
      p.rows * p.cols * (p.op === 1 || p.op === 19 ? 1 : n),
    )
  }
  state(t: number): State {
    const count = this.graph.count,
      buf = new this.Array(count * this.kinds.length)
    for (const p of this.graph.params) {
      for (const [k, kind] of this.kinds.entries()) buf.set(this.view(p, kind), p.offset + k * count)
    }
    return { t, buf }
  }
  load({ buf }: State) {
    const count = this.graph.count
    if (
      buf.length !== this.kinds.length * count &&
      !(this.kinds.length === 3 && buf.length === 4 * count)
    )
      throw Error('Incompatible checkpoint')
    for (const p of this.graph.params) {
      for (const [k, kind] of this.kinds.entries()) {
        let start = p.offset + k * count
        this.view(p, kind).set(buf.subarray(start, start + p.rows * p.cols))
      }
    }
  }
  feed(points: Point[], ids?: number[]) {
    const n = ids?.length ?? points.length
    const x = this.view(this.graph.nodes[0], 0, n),
      y = this.view(this.graph.nodes[1], 0, n)
    for (let i = 0; i < n; i++) {
      const [a, b, z] = points[ids ? ids[i] : i]
      x[i * 2] = a
      x[i * 2 + 1] = b
      y[i] = z
    }
  }
  grad(t: number) {
    const ids = batchIDs(this.c, t)
    this.feed(this.train, ids)
    return this.w.run(ids.length, this.graph.nodes.length - 1, 1)
  }
  update(t: number) {
    const c = this.c,
      lr = lrAt(c, t)
    if (!this.custom)
      return this.w.step(optims.indexOf(c.optimizer), lr, c.momentum, c.decay, t + 1, this.format)

    const args = { w: 0, m: 0, g: 0, beta: c.momentum, t, decay: c.decay, lr }
    for (const p of this.graph.params) {
      const w = this.view(p, master(c.precision) ? 4 : 0),
        g = this.view(p, 1),
        m = this.view(p, 2),
        s = this.view(p, 3)
      for (let i = 0; i < w.length; i++) {
        args.w = w[i]
        args.g = g[i]
        args.m = m[i]
        s[i] = this.custom(args)
      }
    }
    return this.w.step(4, lr, c.momentum, c.decay, t + 1, this.format)
  }
  row(t: number, stalled: number): Row {
    const loss = this.grad(t),
      layers = Array<number>(this.graph.layers).fill(0)
    let weight = 0
    for (const p of this.graph.params) {
      layers[p.layer - 1] += this.w.sumsq(p.id, 1, 1)
      weight += this.w.sumsq(p.id, 0, 1)
    }
    const grad = Math.sqrt(layers.reduce((a, b) => a + b, 0))
    return { t, loss, grad, layers: layers.map(Math.sqrt), weight: Math.sqrt(weight), stalled }
  }
  async extra(row: Row, skipProbe = false, stats?: Profile, final = false) {
    const { c, graph } = this
    if (final || row.t % c.valid === 0 || row.t === c.steps) {
      const started = performance.now()
      this.feed(this.test)
      row.val = this.w.run(c.size, graph.nodes.length - 1, 0)
      let correct = 0
      const logits = this.view(graph.nodes[graph.output], 0, c.size)
      for (let j = 0; j < c.size; j++) correct += Number(+(logits[j] > 0) === this.test[j][2])
      row.acc = correct / c.size
      if (stats) stats.validate += performance.now() - started
    }
    if (!skipProbe && c.probe && (final || row.t % c.probe === 0 || row.t === c.steps)) {
      const started = performance.now()
      const n = c.probeSize || c.size,
        fp64 = c.probeFormat === 'FP64' || (c.probeFormat === 'Same' && c.precision === 'FP64')
      let engine: Machine = this
      if (fp64 !== (this.Array === Float64Array)) {
        engine = this.probeEngine ??= await machine({
          ...c,
          precision: fp64 ? 'FP64' : 'FP32',
          actFormat: 'FP32',
          gradFormat: 'FP32',
          record: 'Replay',
        })
        engine.load(this.state(row.t))
      }
      engine.feed(engine.train)
      const ptr = engine.w.curvature(n, c.iters)
      const [lambda, residual, iters] = new Float64Array(engine.w.memory.buffer, ptr, 3)
      if (stats) {
        stats.probe += performance.now() - started
        stats.probePath = 'WASM'
      }
      Object.assign(row, { lambda, residual, iters, probePath: 'WASM' })
    }
  }
  inspect(start: State, t: number, id: number, source: string, surface: boolean, edges: boolean): View {
    this.load(start)
    for (let i = start.t; i < t; i++) {
      this.grad(i)
      this.update(i)
    }
    const { c, graph } = this
    // Bound the cost of decision-boundary evaluation on very large graphs.
    const side = graph.count > 1e6 ? 18 : graph.count > 150000 ? 38 : graph.count > 20000 ? 64 : 104
    let field
    if (surface) {
      field = new Float32Array(side * side)
      for (let a = 0; a < field.length; a += 512) {
        const n = Math.min(field.length - a, 512)
        const x = this.view(graph.nodes[0], 0, n)
        for (let i = 0; i < n; i++) {
          x[2 * i] = 4.4 * (((a + i) % side) / (side - 1) - 0.5)
          x[2 * i + 1] = 4.4 * (0.5 - Math.floor((a + i) / side) / (side - 1))
        }
        this.w.run(n, graph.output, 0)
        const logits = this.view(graph.nodes[graph.output], 0, n)
        for (let j = 0; j < n; j++) field[a + j] = 1 / (1 + Math.exp(-logits[j]))
      }
    }
    const loss = this.grad(t),
      p = graph.nodes[id] ?? graph.nodes[0],
      n = c.batch
    const out: View = {
      t,
      surface: field,
      side,
      loss,
      ids: batchIDs(c, t),
      node: p.id,
      v: this.view(p, 0, n).slice(),
      g: this.view(p, 1, n).slice(),
      stats: graph.nodes.map((q) => {
        const len = this.view(q, 0, n).length
        return {
          v: Math.sqrt(this.w.sumsq(q.id, 0, n) / len),
          g: Math.sqrt(this.w.sumsq(q.id, 1, n) / len),
        }
      }),
      edges: [],
      from: start.t,
      source,
    }
    if (edges && p.op === 2) {
      const inputs = p.from.map((id) => this.view(graph.nodes[id], 0, n))
      if (inputs.reduce((a, b) => a + b.length, 0) <= 1e6) out.operands = inputs.map((x) => x.slice())
    }
    if (p.op === 1) {
      if (master(c.precision)) out.master = this.view(p, 4).slice()
      out.m = this.view(p, 2).slice()
      out.s = this.view(p, 3).slice()
    }
    if (edges)
      for (const q of graph.nodes)
        q.from.forEach((x, side) => {
          if (x !== p.id) return
          const ptr = this.w.edge(q.id, side, n)
          out.edges.push({
            id: q.id,
            side,
            value: new this.Array(this.w.memory.buffer, ptr, out.g.length).slice(),
          })
        })
    return out
  }
}
