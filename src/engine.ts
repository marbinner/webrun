import type { Reading, MonitorState } from './timing'
import { imageSets, imagePreview, prepareImages, type Images } from './images'
import { Op, isBatched, BufferKind, checkpointBlocks, optimizerCodes } from './abi'
import { data, rng, batchIDs, type Point } from './data'
import { type Config, master, storageFormat, lrAt, limits } from './config'
import type { Profile } from './execution'
import { type Graph, type Tensor, batchCapacity, compile, customUpdate } from './graph'
interface Wasm {
  memory: WebAssembly.Memory
  reset(wide: number, act: number, grad: number): void
  node(op: Op, a: number, b: number, rows: number, cols: number, n: number, rowIndex: number): void
  coefficients(a: number, b: number, c: number, mu: number, d: number): void
  ptr(i: number, kind: BufferKind): number
  run(n: number, end: number, back: number): number
  precision(mode: number, seed: number): void
  scratch(n: number): number
  ritz(n: number): number
  capture(enabled: number): number
  step(opt: number, lr: number, beta: number, decay: number, t: number, fmt: number): number
  round_weights(fmt: number): void
  sumsq(i: number, kind: BufferKind, n: number): number
  edge(i: number, side: number, n: number): number
  curvature(n: number, iters: number): number
}
let module: Promise<WebAssembly.Module>
export type Floats = Float32Array | Float64Array
export type State = { t: number; buf: Floats; direction?: Float64Array; monitor?: MonitorState }
export type Row = {
  t: number
  loss: number
  signal?: Reading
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
export type Surface = { t: number; surface: Float32Array; side: number; pixels?: Uint8Array }
export type View = {
  t: number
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
export async function machine(c: Config, start?: State) {
  module ??= fetch(self.location.origin + import.meta.env.BASE_URL + 'engine.wasm?v=34').then(
    async (r) => {
      if (!r.ok) throw Error('Missing engine.wasm. Run npm run wasm.')
      return WebAssembly.compile(await r.arrayBuffer())
    },
  )
  await prepareImages(c)
  const w = (await WebAssembly.instantiate(await module)).exports as unknown as Wasm
  return new Machine(c, w, start)
}
export function interval(c: Config, g: Graph) {
  if (c.record === 'Full') return 1
  if (c.record === 'Replay') return c.steps
  const size = g.stateBytes
  return c.record === 'Auto' && g.traceBytes < limits.autoHistory
    ? 1
    : Math.max(10, Math.ceil(c.steps / Math.max(1, Math.floor(limits.checkpoints / size) - 1)))
}
export class Machine {
  graph: Graph
  train: readonly Point[] | Images
  test: readonly Point[] | Images
  Array: typeof Float32Array | typeof Float64Array
  format: number
  kinds: readonly BufferKind[]
  custom?: ReturnType<typeof customUpdate>
  probeEngine?: Machine
  constructor(
    public c: Config,
    public w: Wasm,
    start?: State,
  ) {
    this.graph = compile(c)
    this.Array = c.precision === 'FP64' ? Float64Array : Float32Array
    this.format = storageFormat(c.precision)
    this.kinds = checkpointBlocks(master(c.precision))
    const images = imageSets(c)
    this.train = images?.train ?? data(c)
    this.test = images?.test ?? data(c, true)
    if (c.optimizer === 'Custom') this.custom = customUpdate(c.update)
    w.reset(+(this.Array === Float64Array), storageFormat(c.actFormat), storageFormat(c.gradFormat))
    w.precision(master(c.precision) ? 1 : c.precision === 'BF16 stochastic' ? 2 : 0, c.seed)
    for (const p of this.graph.nodes) {
      w.node(p.op, p.from[0] ?? 0, p.from[1] ?? 0, p.rows, p.cols, batchCapacity(c), p.rowIndex ?? 0)
      if (p.coefficients) {
        const { a, b, c, mu = 0, d = 0 } = p.coefficients
        w.coefficients(a, b, c, mu, d)
      }
    }
    if (start) this.load(start)
    else this.initializeWeights()
  }

  // Write directly into the WASM parameter blocks. Optimizer buffers are
  // already zeroed on construction and untouched by GPU validation.
  initializeWeights() {
    const { c, graph } = this
    const random = rng(c.seed)
    for (const p of graph.params) {
      const buf = this.view(p)
      if (p.name.startsWith('b')) {
        buf.fill(0)
        continue
      }
      if (p.name === 'R' + p.layer) {
        // An orthonormal DCT-II basis with seeded row signs. Only initialization
        // is constrained: the optimizer updates R like any other matrix.
        for (let i = 0; i < p.rows; i++) {
          const scale = (random() < 0.5 ? -1 : 1) * Math.sqrt((i === 0 ? 1 : 2) / p.cols)
          for (let j = 0; j < p.cols; j++)
            buf[i * p.cols + j] = scale * Math.cos((Math.PI * i * (j + 0.5)) / p.cols)
        }
        continue
      }
      const bound = c.scale * Math.sqrt(6 / (p.rows + (c.init === 'Xavier' ? p.cols : 0)))
      for (let j = 0; j < p.rows * p.cols; j++) {
        buf[j] =
          c.init === 'Normal'
            ? c.scale *
              Math.sqrt((-2 * Math.log(1 - random())) / p.rows) *
              Math.cos(2 * Math.PI * random())
            : (random() * 2 - 1) * bound
      }
    }

    this.w.round_weights(this.format)
  }

  // GPU lanes share a shape and precision. Only samples, seeds and
  // hyperparameters may vary. No optimizer steps run on this workspace.
  selectLane(c: Config) {
    if (this.c === c) return
    this.c = c
    const images = imageSets(c)
    this.train = images?.train ?? data(c)
    this.test = images?.test ?? data(c, true)
    this.w.precision(master(c.precision) ? 1 : c.precision === 'BF16 stochastic' ? 2 : 0, c.seed)
  }

  loadWeights({ buf }: State) {
    for (const p of this.graph.params)
      this.view(p).set(buf.subarray(p.offset, p.offset + p.rows * p.cols))
  }
  view(p: Tensor, k: BufferKind = BufferKind.Value, n = 1) {
    return new this.Array(
      this.w.memory.buffer,
      this.w.ptr(p.id, k),
      p.rows * p.cols * (isBatched(p.op) ? n : 1),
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
        const start = p.offset + k * count
        this.view(p, kind).set(buf.subarray(start, start + p.rows * p.cols))
      }
    }
  }
  feed(points: readonly Point[] | Images, ids?: readonly number[], count = points.length) {
    const n = ids?.length ?? count
    const x = this.view(this.graph.nodes[0], BufferKind.Value, n),
      y = this.view(this.graph.nodes[1], BufferKind.Value, n)
    if ('rows' in points) {
      y.fill(0)
      for (let i = 0; i < n; i++) {
        const j = ids ? ids[i] : i
        x.set(points.rows[j], i * points.shape.features)
        y[i * 10 + (points.ids[j] % 10)] = 1
      }
      return
    }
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
  update(t: number, rateScale = 1) {
    const c = this.c,
      lr = lrAt(c, t) * rateScale
    if (!this.custom)
      return this.w.step(
        optimizerCodes[c.optimizer as keyof typeof optimizerCodes],
        lr,
        c.momentum,
        c.decay,
        t + 1,
        this.format,
      )

    const args = { w: 0, m: 0, g: 0, beta: c.momentum, t, decay: c.decay, lr }
    for (const p of this.graph.params) {
      const w = this.view(p, master(c.precision) ? BufferKind.Master : BufferKind.Value),
        g = this.view(p, BufferKind.Gradient),
        m = this.view(p, BufferKind.Momentum),
        s = this.view(p, BufferKind.SecondMoment)
      for (let i = 0; i < w.length; i++) {
        args.w = w[i]
        args.g = g[i]
        args.m = m[i]
        s[i] = this.custom(args)
      }
    }
    return this.w.step(optimizerCodes.Custom, lr, c.momentum, c.decay, t + 1, this.format)
  }
  row(t: number, stalled: number): Row {
    const loss = this.grad(t),
      layers = Array<number>(this.graph.layers).fill(0)
    let weight = 0
    for (const p of this.graph.params) {
      layers[p.layer - 1] += this.w.sumsq(p.id, BufferKind.Gradient, 1)
      weight += this.w.sumsq(p.id, BufferKind.Value, 1)
    }
    const grad = Math.sqrt(layers.reduce((a, b) => a + b, 0))
    for (let i = 0; i < layers.length; i++) layers[i] = Math.sqrt(layers[i])
    return { t, loss, grad, layers, weight: Math.sqrt(weight), stalled }
  }
  async extra(row: Pick<Row, 't'> & Partial<Row>, skipProbe = false, stats?: Profile, final = false) {
    const { c, graph } = this
    if (final || row.t % c.valid === 0 || row.t === c.steps) {
      const started = performance.now()
      this.feed(this.test)
      const size = this.test.length
      row.val = this.w.run(size, graph.nodes.length - 1, 0)
      let correct = 0
      const logits = this.view(graph.nodes[graph.output], BufferKind.Value, size)
      if ('rows' in this.test) {
        for (let i = 0; i < size; i++) {
          let best = 0
          for (let k = 1; k < 10; k++) if (logits[i * 10 + k] > logits[i * 10 + best]) best = k
          if (best === this.test.ids[i] % 10) correct++
        }
      } else for (let j = 0; j < size; j++) correct += Number(+(logits[j] > 0) === this.test[j][2])
      row.acc = correct / size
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
        for (const p of graph.params) engine.view(p).set(this.view(p))
      }
      engine.feed(this.train, undefined, n)
      const ptr = engine.w.curvature(n, c.iters)
      const [lambda, residual, iters] = new Float64Array(engine.w.memory.buffer, ptr, 3)
      if (stats) {
        stats.probe += performance.now() - started
        stats.probePath = 'WASM'
      }
      Object.assign(row, { lambda, residual, iters, probePath: 'WASM' })
    }
  }
  advance(from: number, to: number) {
    for (let t = from; t < to; t++) {
      this.grad(t)
      this.update(t)
    }
  }

  decisionSurface(t: number): Surface {
    const { c, graph } = this
    if ('rows' in this.test) {
      this.feed(this.test, undefined, 10)
      this.w.run(10, graph.output, 0)
      const surface = Float32Array.from(this.view(graph.nodes[graph.output], BufferKind.Value, 10))
      return { t, side: this.test.shape.original, surface, pixels: imagePreview(c, this.test) }
    }
    // Bound the cost of decision-boundary evaluation on very large graphs.
    const side = graph.count > 1e6 ? 18 : graph.count > 150000 ? 38 : graph.count > 20000 ? 64 : 104
    const field = new Float32Array(side * side)
    const chunk = Math.min(512, batchCapacity(c))
    for (let a = 0; a < field.length; a += chunk) {
      const n = Math.min(field.length - a, chunk)
      const x = this.view(graph.nodes[0], BufferKind.Value, n)
      for (let i = 0; i < n; i++) {
        x[2 * i] = 4.4 * (((a + i) % side) / (side - 1) - 0.5)
        x[2 * i + 1] = 4.4 * (0.5 - Math.floor((a + i) / side) / (side - 1))
      }
      this.w.run(n, graph.output, 0)
      const logits = this.view(graph.nodes[graph.output], BufferKind.Value, n)
      for (let j = 0; j < n; j++) field[a + j] = 1 / (1 + Math.exp(-logits[j]))
    }
    return { t, side, surface: field }
  }

  // The full forward/backward pass and graph norms are independent of the
  // tensor selected in the inspector. Keep them until the cursor moves.
  graphSummary(t: number) {
    const n = this.c.batch
    return {
      t,
      loss: this.grad(t),
      ids: batchIDs(this.c, t),
      stats: this.graph.nodes.map((q) => {
        const len = q.rows * q.cols * (isBatched(q.op) ? n : 1)
        return {
          v: Math.sqrt(this.w.sumsq(q.id, BufferKind.Value, n) / len),
          g: Math.sqrt(this.w.sumsq(q.id, BufferKind.Gradient, n) / len),
        }
      }),
    }
  }

  inspect(summary: ReturnType<Machine['graphSummary']>, id: number, source: string, from: number): View {
    const { c, graph } = this
    const n = c.batch
    const p = graph.nodes[id] ?? graph.nodes[0]
    const out: View = {
      ...summary,
      node: p.id,
      v: this.view(p, BufferKind.Value, n).slice(),
      g: this.view(p, BufferKind.Gradient, n).slice(),
      edges: [],
      from,
      source,
    }
    if (p.op === Op.MM) {
      const inputs = p.from.map((id) => this.view(graph.nodes[id], BufferKind.Value, n))
      if (inputs.reduce((a, b) => a + b.length, 0) <= 1e6) out.operands = inputs.map((x) => x.slice())
    }
    if (p.op === Op.PARAM) {
      if (master(c.precision)) out.master = this.view(p, BufferKind.Master).slice()
      out.m = this.view(p, BufferKind.Momentum).slice()
      out.s = this.view(p, BufferKind.SecondMoment).slice()
    }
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
