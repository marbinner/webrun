import { imageSets } from './images'
import bend from './bend.wgsl?raw'
import source from './train.wgsl?raw'
import { type Config, lrAt } from './config'
import { data, batchIDs } from './data'
import { denseLayout, chunk } from './gpu-layout'
import { type Graph } from './graph'
import { type State, type Row } from './engine'
export async function device() {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw Error('WebGPU is unavailable on this browser or device.')
  const dev = await adapter.requestDevice()
  const mod = dev.createShaderModule({ code: source + '\n' + bend })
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
    [
      'forward',
      'backward',
      'update',
      'reduce',
      'tileForward',
      'tileBackward',
      'tileUpdate',
      'classify',
    ].map((entryPoint) =>
      dev.createComputePipelineAsync({ layout, compute: { module: mod, entryPoint } }),
    ),
  )
  return { dev, pipes, group }
}
export type GPUContext = Awaited<ReturnType<typeof device>>
export class GpuBatch {
  private resources: GPUBuffer[] = []
  private buffers: GPUBuffer[]
  private bindings: GPUBindGroup
  private stepStride: number
  private plan: { pipe: number; x: number; y: number; offset: number }[] = []
  private samples
  private sampleWidth: number
  private input: Float32Array<ArrayBuffer>
  private settings: Float32Array<ArrayBuffer>
  private noise: Uint32Array<ArrayBuffer>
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
    const { features, blocks, storage, command, coefficientWords } = denseLayout(c, graph, lanes, b)
    this.blocks = blocks
    this.stateSize = count * lanes * this.blocks
    this.metricSize = lanes * (depth + 1) * 4
    this.sampleWidth = graph.nodes[0].cols + 1
    this.samples = configs.map((c) => imageSets(c)?.train ?? data(c))
    this.input = new Float32Array(b * this.sampleWidth * lanes * chunk)
    this.settings = new Float32Array(6 * lanes * chunk)
    this.noise = new Uint32Array(this.settings.buffer)
    const stride = Math.max(256, dev.limits.minUniformBufferOffsetAlignment)
    this.stepStride = (depth + 1) * stride
    const u = GPUBufferUsage
    const make = (size: number, usage = u.STORAGE | u.COPY_SRC | u.COPY_DST) => {
      const buf = dev.createBuffer({ size: size * 4, usage })
      this.resources.push(buf)
      return buf
    }
    // A final command reduces every layer in one dispatch. The uniforms
    // already have 256-byte alignment, leaving room for 36 parameter offsets.
    const boundaries = graph.params.filter((_, i) => i % 2 === 0).map((p) => p.offset)
    boundaries.push(count)
    if (boundaries.length > 36) throw Error('Too many layers for the GPU reduction layout')
    const commands = new Uint32Array((chunk * this.stepStride) / 4)
    for (let slot = 0; slot < chunk; slot++) {
      for (let i = 0; i <= depth; i++) {
        const offset = slot * this.stepStride + i * stride
        if (i === depth) commands.set(boundaries, offset / 4 + 24)
        commands.set(
          [
            ...command(i),
            slot,
            storage,
            +(c.optimizer === 'AdamW'),
            c.loss === 'Half-squared' ? 2 : +(c.loss === 'MSE'),
            ...coefficientWords,
            this.sampleWidth,
          ],
          offset / 4,
        )
      }
    }
    const tile = (i: number) => i > 0 && i < depth - 1 && c.width >= 32 && b >= 16
    const matrix = (pipe: number, w: number, h: number, i: number) => {
      const size = tile(i) ? 16 : 8
      this.plan.push({
        pipe: tile(i) ? pipe + 4 : pipe,
        x: Math.ceil(w / size),
        y: Math.ceil(h / size),
        offset: i * stride,
      })
    }
    for (let i = 0; i < depth; i++) matrix(0, graph.params[2 * i].cols, b, i)
    if (graph.nodes[graph.output].cols > 1)
      this.plan.push({ pipe: 7, x: Math.ceil(b / 64), y: 1, offset: (depth - 1) * stride })
    for (let i = depth - 1; i >= 0; i--) {
      const w = graph.params[2 * i]
      if (i > 0) matrix(1, w.rows, b, i)
      if (tile(i)) matrix(2, w.cols, w.rows + 1, i)
      else
        this.plan.push({
          pipe: 2,
          x: Math.ceil(((w.rows + 1) * w.cols) / 128),
          y: 1,
          offset: i * stride,
        })
    }
    this.plan.push({ pipe: 3, x: depth + 1, y: 1, offset: depth * stride })
    this.buffers = [
      make(commands.length, u.UNIFORM | u.COPY_DST),
      make(this.stateSize),
      make(b * lanes * features),
      make(b * lanes * features),
      make(b * this.sampleWidth * lanes * chunk),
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
        resource: { buffer, size: binding === 0 ? 240 : undefined },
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
    const { input, settings, noise } = this
    const enc = dev.createCommandEncoder(),
      pass = enc.beginComputePass()
    for (let s = 0; s < amount; s++) {
      const step = t + s
      const correction2 = 1 - 0.999 ** (step + 1)
      const salt = Math.imul(step + 1, 0x9e3779b9)
      cs.forEach((c, lane) => {
        const k = s * lanes + lane
        const ids = batchIDs(c, step)
        const samples = this.samples[lane]
        if ('rows' in samples) {
          for (let i = 0, p = k * b * this.sampleWidth; i < b; i++, p += this.sampleWidth) {
            input.set(samples.rows[ids[i]], p)
            input[p + this.sampleWidth - 1] = samples.ids[ids[i]] % 10
          }
        } else
          for (let i = 0, p = k * b * 3; i < b; i++, p += 3) {
            const point = samples[ids[i]]
            input[p] = point[0]
            input[p + 1] = point[1]
            input[p + 2] = point[2]
          }
        const offset = k * 6
        settings[offset] = lrAt(c, step)
        settings[offset + 1] = c.momentum
        settings[offset + 2] = c.decay
        settings[offset + 3] = 1 - c.momentum ** (step + 1)
        settings[offset + 4] = correction2
        noise[offset + 5] = c.seed ^ salt
      })
      for (const op of this.plan) {
        pass.setPipeline(pipes[op.pipe])
        pass.setBindGroup(0, this.bindings, [s * this.stepStride + op.offset])
        pass.dispatchWorkgroups(op.x, op.y, lanes)
      }
    }
    pass.end()
    const metricBytes = this.metricSize * amount * 4
    enc.copyBufferToBuffer(this.buffers[7], 0, this.read, 0, metricBytes)
    if (save) enc.copyBufferToBuffer(this.buffers[1], 0, this.stateRead, 0, this.stateSize * 4)
    dev.queue.writeBuffer(this.buffers[4], 0, input, 0, amount * lanes * b * this.sampleWidth)
    dev.queue.writeBuffer(this.buffers[5], 0, settings, 0, amount * lanes * 6)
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
