import bend from './bend.wgsl?raw'
import source from './curvature.wgsl?raw'
import type { Config } from './config'
import { data } from './data'
import { denseLayout } from './gpu-layout'
import type { Graph } from './graph'
import type { GPUContext } from './gpu'
import type { Machine } from './engine'

async function pipelines(ctx: GPUContext) {
  const { dev, group } = ctx
  const module = dev.createShaderModule({ code: source + '\n' + bend })
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error')
  if (errors.length) throw Error(errors.map((m) => m.lineNum + ' ' + m.message).join(' '))
  const layout = dev.createPipelineLayout({ bindGroupLayouts: [group] })
  return Promise.all(
    ['forward', 'backward', 'hvp', 'project', 'subtract', 'lengthOfVector', 'normalizeVector'].map(
      (entryPoint) => dev.createComputePipelineAsync({ layout, compute: { module, entryPoint } }),
    ),
  )
}
const compiled = new WeakMap<GPUDevice, ReturnType<typeof pipelines>>()

export async function createProbe(ctx: GPUContext, cs: Config[], g: Graph, state: GPUBuffer) {
  const { dev } = ctx
  const c = cs[0],
    lanes = cs.length,
    n = c.probeSize || c.size,
    depth = g.layers,
    count = g.count
  const iters = Math.min(c.iters, count)
  const { features, blocks, command, coefficientWords } = denseLayout(c, g, lanes, n)
  const stride = Math.max(256, dev.limits.minUniformBufferOffsetAlignment)
  if (!compiled.has(dev)) compiled.set(dev, pipelines(ctx))
  const pipes = await compiled.get(dev)!
  const resources: GPUBuffer[] = []
  const u = GPUBufferUsage
  function make(words: number, usage = u.STORAGE | u.COPY_DST) {
    const buf = dev.createBuffer({ size: words * 4, usage })
    resources.push(buf)
    return buf
  }
  const commands = new Uint32Array((iters * depth * stride) / 4)
  const plan: number[][] = []
  const ceil = (n: number) => Math.ceil(n / 16)
  for (let iter = 0; iter < iters; iter++) {
    const offset = (i: number) => (iter * depth + i) * stride
    for (let i = 0; i < depth; i++) {
      const w = g.params[2 * i]
      commands.set(
        [...command(i), iter, blocks, iters, +(c.loss === 'MSE'), ...coefficientWords],
        offset(i) / 4,
      )
      plan.push([0, ceil(w.cols), ceil(n), offset(i)])
    }
    for (let i = depth - 1; i >= 0; i--) {
      const w = g.params[2 * i]
      if (i > 0) plan.push([1, ceil(w.rows), ceil(n), offset(i)])
      plan.push([2, ceil(w.cols), ceil(w.rows + 1), offset(i)])
    }
    const groups = Math.ceil(count / 256)
    plan.push([3, iter + 1, 1, offset(0)], [4, groups, 1, offset(0)], [5, 1, 1, offset(0)])
    if (iter + 1 < iters) plan.push([6, groups, 1, offset(0)])
  }
  const output = 2 * lanes * iters
  const buffers = [
    make(commands.length, u.UNIFORM | u.COPY_DST),
    state,
    make(n * lanes * features * 2),
    make(n * lanes * features * 2),
    make(n * lanes * 3),
    make(1),
    make(count * (iters + 1) * lanes),
    make(output + lanes * iters, u.STORAGE | u.COPY_SRC),
  ]
  const read = make(output, u.MAP_READ | u.COPY_DST)
  const group = dev.createBindGroup({
    layout: ctx.group,
    entries: buffers.map((buffer, binding) => ({
      binding,
      resource: { buffer, size: binding === 0 ? 96 : undefined },
    })),
  })
  dev.queue.writeBuffer(buffers[0], 0, commands)
  const samples = new Float32Array(lanes * n * 3)
  cs.forEach((config, lane) => {
    const points = data(config)
    for (let j = 0; j < n; j++) samples.set(points[j], 3 * (lane * n + j))
  })
  dev.queue.writeBuffer(buffers[4], 0, samples)
  // Match Rust's starting vector. Slot zero survives all iterations and can be reused.
  let seed = 1729,
    norm = 0
  const q = new Float32Array(count)
  for (let i = 0; i < count; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    const x = seed / 4294967296 - 0.5
    norm += x * x
    q[i] = x
  }
  norm = Math.sqrt(norm)
  for (let i = 0; i < count; i++) q[i] /= norm
  for (let lane = 0; lane < lanes; lane++) dev.queue.writeBuffer(buffers[6], lane * count * 4, q)
  return {
    destroy() {
      for (const b of resources) b.destroy()
    },
    async run(m: Machine) {
      const enc = dev.createCommandEncoder(),
        pass = enc.beginComputePass()
      for (const [pipe, x, y, offset] of plan) {
        pass.setPipeline(pipes[pipe])
        pass.setBindGroup(0, group, [offset])
        pass.dispatchWorkgroups(x, y, lanes)
      }
      pass.end()
      enc.copyBufferToBuffer(buffers[7], 0, read, 0, output * 4)
      dev.queue.submit([enc.finish()])
      await read.mapAsync(GPUMapMode.READ)
      try {
        const values = new Float32Array(read.getMappedRange())
        const w = m.w
        const ptr = w.scratch(iters * 2)
        return cs.map((_, i) => {
          new Float64Array(w.memory.buffer, ptr, 2 * iters).set(
            values.subarray(i * 2 * iters, (i + 1) * 2 * iters),
          )
          const out = w.ritz(iters)
          const [lambda, residual, iterations] = new Float64Array(w.memory.buffer, out, 3)
          return { lambda, residual, iters: iterations, probePath: 'WebGPU' }
        })
      } finally {
        read.unmap()
      }
    },
  }
}
