import source from './train.wgsl?raw'
import { type Config, master, data, acts, batchIDs, lrAt } from './config'
import { type Graph } from './graph'
import { type State, type Row } from './engine'
export function compatible(c: Config) {
  return (
    ['MLP', 'Linear', 'Deep linear'].includes(c.model) &&
    ['FP32', 'BF16', 'BF16 + master', 'BF16 stochastic'].includes(c.precision) &&
    c.actFormat === 'FP32' &&
    c.gradFormat === 'FP32' &&
    ['SGD', 'AdamW'].includes(c.optimizer) &&
    c.loss !== 'Custom' &&
    (c.model !== 'MLP' || [0, 1, 3, 5].includes(acts.indexOf(c.activation)))
  )
}
const chunk = 16
export function laneLimit(c: Config, g: Graph) {
  const bytes = g.count * 48 + c.batch * (16 + 8 * c.width * c.depth + chunk * 12)
  return Math.min(32, Math.floor(120e6 / bytes))
}
export async function device() {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw Error('WebGPU is unavailable on this browser or device.')
  const dev = await adapter.requestDevice()
  const mod = dev.createShaderModule({ code: source })
  const errors = (await mod.getCompilationInfo()).messages.filter((m) => m.type === 'error')
  if (errors.length) throw Error(errors.map((m) => m.lineNum + ' ' + m.message).join('; '))
  const group = dev.createBindGroupLayout({
    entries: Array.from({ length: 8 }, (_, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer:
        binding === 0
          ? { hasDynamicOffset: true, type: 'uniform' as const }
          : {
              type:
                binding === 4 || binding === 5 ? ('read-only-storage' as const) : ('storage' as const),
            },
    })),
  })
  const layout = dev.createPipelineLayout({ bindGroupLayouts: [group] })
  const pipes = await Promise.all(
    ['forward', 'backward', 'update', 'reduce', 'tileForward', 'tileBackward', 'tileUpdate'].map(
      (entryPoint) => dev.createComputePipelineAsync({ layout, compute: { module: mod, entryPoint } }),
    ),
  )
  return { dev, pipes, group }
}
export type GPUContext = Awaited<ReturnType<typeof device>>
export class GpuBatch {
  private resources: GPUBuffer[] = []
  private buffers: GPUBuffer[]
  private bindings: GPUBindGroup
  private sets: number[] = []
  private plan: { pipe: number; x: number; y: number; offset: number }[] = []
  private samples
  private blocks: number
  private stateSize: number
  private metricSize: number
  private read: GPUBuffer
  private stateRead: GPUBuffer
  constructor(
    private ctx: GPUContext,
    private configs: Config[],
    private graph: Graph,
    states: State[],
  ) {
    const { dev, group } = ctx,
      c = configs[0],
      lanes = configs.length
    const { layers: depth, count } = graph
    const b = c.batch
    const features = 3 + (depth - 1) * c.width
    this.blocks = master(c.precision) ? 4 : 3
    this.stateSize = count * lanes * this.blocks
    this.metricSize = lanes * (depth + 1) * 4
    this.samples = configs.map((c) => data(c))
    const stride = Math.max(256, dev.limits.minUniformBufferOffsetAlignment)
    const u = GPUBufferUsage
    const make = (size: number, usage = u.STORAGE | u.COPY_SRC | u.COPY_DST) => {
      const buf = dev.createBuffer({ size: size * 4, usage })
      this.resources.push(buf)
      return buf
    }
    const commands = new Uint32Array((chunk * (depth + 1) * stride) / 4)
    for (let slot = 0; slot < chunk; slot++) {
      for (let i = 0; i <= depth; i++) {
        const j = Math.min(depth - 1, i),
          w = graph.params[2 * j],
          x = j === 0 ? 0 : 2 + (j - 1) * c.width
        const offset = (slot * (depth + 1) + i) * stride
        commands.set(
          [
            b,
            lanes,
            count,
            features,
            w.rows,
            w.cols,
            x,
            x + w.rows,
            w.offset,
            i,
            depth,
            c.model === 'MLP' ? acts.indexOf(c.activation) : 5,
            slot,
            ['FP32', 'BF16', 'BF16 + master', 'BF16 stochastic'].indexOf(c.precision),
            +(c.optimizer === 'AdamW'),
            +(c.loss === 'MSE'),
          ],
          offset / 4,
        )
        if (slot === 0) this.sets.push(offset)
      }
    }
    const tile = (i: number) => i > 0 && i < depth - 1 && c.width >= 32 && b >= 16
    const matrix = (pipe: number, w: number, h: number, i: number) => {
      const size = tile(i) ? 16 : 8
      this.plan.push({
        pipe: tile(i) ? pipe + 4 : pipe,
        x: Math.ceil(w / size),
        y: Math.ceil(h / size),
        offset: this.sets[i],
      })
    }
    for (let i = 0; i < depth; i++) matrix(0, graph.params[2 * i].cols, b, i)
    for (let i = depth - 1; i >= 0; i--) {
      const w = graph.params[2 * i]
      if (i > 0) matrix(1, w.rows, b, i)
      if (tile(i)) matrix(2, w.cols, w.rows + 1, i)
      else
        this.plan.push({
          pipe: 2,
          x: Math.ceil(((w.rows + 1) * w.cols) / 128),
          y: 1,
          offset: this.sets[i],
        })
      this.plan.push({ pipe: 3, x: 1, y: 1, offset: this.sets[i] })
    }
    this.plan.push({ pipe: 3, x: 1, y: 1, offset: this.sets[depth] })
    this.buffers = [
      make(commands.length, u.UNIFORM | u.COPY_DST),
      make(this.stateSize),
      make(b * lanes * features),
      make(b * lanes * features),
      make(b * 3 * lanes * chunk),
      make(6 * lanes * chunk),
      make(count * 4 * lanes),
      make(this.metricSize * chunk),
    ]
    this.read = make(this.metricSize * chunk, u.MAP_READ | u.COPY_DST)
    this.stateRead = make(this.stateSize, u.MAP_READ | u.COPY_DST)
    this.bindings = dev.createBindGroup({
      layout: group,
      entries: this.buffers.map((buffer, binding) => ({
        binding,
        resource: { buffer, size: binding === 0 ? 64 : undefined },
      })),
    })
    dev.queue.writeBuffer(this.buffers[0], 0, commands)
    states.forEach(({ buf }, lane) =>
      dev.queue.writeBuffer(
        this.buffers[1],
        lane * count * 4 * this.blocks,
        buf as Float32Array<ArrayBuffer>,
      ),
    )
  }
  get state() {
    return this.buffers[1]
  }
  async advance(t: number, amount: number, save: boolean) {
    const { dev, pipes } = this.ctx,
      cs = this.configs,
      lanes = cs.length,
      b = cs[0].batch
    const input = new Float32Array(b * 3 * amount * lanes),
      settings = new Float32Array(6 * amount * lanes)
    const noise = new Uint32Array(settings.buffer)
    const enc = dev.createCommandEncoder(),
      pass = enc.beginComputePass()
    for (let s = 0; s < amount; s++) {
      cs.forEach((c, lane) => {
        const k = s * lanes + lane
        const ids = batchIDs(c, t + s)
        for (let i = 0; i < b; i++) input.set(this.samples[lane][ids[i]], (k * b + i) * 3)
        settings.set(
          [lrAt(c, t + s), c.momentum, c.decay, 1 - c.momentum ** (t + s + 1), 1 - 0.999 ** (t + s + 1)],
          k * 6,
        )
        noise[k * 6 + 5] = c.seed ^ Math.imul(t + s + 1, 0x9e3779b9)
      })
      for (const op of this.plan) {
        pass.setPipeline(pipes[op.pipe])
        pass.setBindGroup(0, this.bindings, [s * (this.sets.at(-1)! + this.sets[1]) + op.offset])
        pass.dispatchWorkgroups(op.x, op.y, lanes)
      }
    }
    pass.end()
    const metricBytes = this.metricSize * amount * 4
    enc.copyBufferToBuffer(this.buffers[7], 0, this.read, 0, metricBytes)
    if (save) enc.copyBufferToBuffer(this.buffers[1], 0, this.stateRead, 0, this.stateSize * 4)
    dev.queue.writeBuffer(this.buffers[4], 0, input)
    dev.queue.writeBuffer(this.buffers[5], 0, settings)
    dev.queue.submit([enc.finish()])
    await Promise.all([
      this.read.mapAsync(GPUMapMode.READ, 0, metricBytes),
      save ? this.stateRead.mapAsync(GPUMapMode.READ) : undefined,
    ])
    const m = new Float32Array(this.read.getMappedRange(0, metricBytes))
    const weights = save ? new Float32Array(this.stateRead.getMappedRange()) : null
    const batches = cs.map((_, lane) => {
      const rows: Row[] = []
      for (let s = 0; s < amount; s++) {
        let grad = 0,
          weight = 0,
          same = 0,
          updates = 0
        const layers = []
        let pos = (s * lanes + lane) * (this.graph.layers + 1) * 4
        for (let i = 0; i < this.graph.layers; i++, pos += 4) {
          layers.push(Math.sqrt(m[pos]))
          grad += m[pos]
          weight += m[pos + 1]
          same += m[pos + 2]
          updates += m[pos + 3]
        }
        rows.push({
          t: t + s,
          loss: m[pos],
          grad: Math.sqrt(grad),
          layers,
          weight: Math.sqrt(weight),
          stalled: same / Math.max(1, updates),
        })
      }
      const n = this.graph.count * this.blocks
      return {
        rows,
        state: weights ? { t: t + amount, buf: weights.slice(lane * n, (lane + 1) * n) } : null,
      }
    })
    this.read.unmap()
    if (weights) this.stateRead.unmap()
    return batches
  }
  // A stop request can arrive between scheduled readbacks of a single run.
  async snapshot(t: number): Promise<State> {
    const { dev } = this.ctx
    if (this.configs.length !== 1) throw Error('Expected a single trajectory')
    const enc = dev.createCommandEncoder()
    enc.copyBufferToBuffer(this.buffers[1], 0, this.stateRead, 0, this.stateSize * 4)
    dev.queue.submit([enc.finish()])
    await this.stateRead.mapAsync(GPUMapMode.READ)
    const buf = new Float32Array(this.stateRead.getMappedRange()).slice()
    this.stateRead.unmap()
    return { t, buf }
  }
  destroy() {
    for (const r of this.resources) r.destroy()
  }
}
