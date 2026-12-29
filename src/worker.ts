import { cpu } from './cpu'
import { groupTasks, memoryBudget, cpuLimit, type Task, type Profile } from './execution'
import { trainGpu, calibrate } from './train-gpu'
import {
  send as post,
  type Client,
  type TrainingRequest,
  type TrainingEvent,
  type LaneRequest,
  type LaneEvent,
} from './protocol'
import { limits } from './config'
import { compatible, laneLimit, probeMemory } from './gpu-layout'
import { type State } from './engine'
import { compile } from './graph'
import { device, type GPUContext } from './gpu'

const send = post<TrainingEvent>
const wait = (ms = 0) => new Promise<void>((r) => setTimeout(r, ms))
let paused = false,
  stopping = false,
  context: GPUContext | undefined,
  noGPU = false
async function yieldUI() {
  await wait()
  while (paused) await wait(35)
}
const runtime = { send, yieldUI, stopping: () => stopping }
const gpuRuntime = {
  ...runtime,
  yieldUI: async () => {
    while (paused) await wait(35)
  },
}
type Lane = Client<LaneRequest, LaneEvent>
const children = new Set<Lane>()
async function pool(
  tasks: Task[],
  threads: number,
  reason: string,
  calibration?: Profile['calibration'],
) {
  const active = new Set<number>()
  // Keep workers and their compiled WASM modules warm across shape groups.
  // Each run still has its own memory and optimizer state.
  const idle = [...children]
  async function lane() {
    let child = idle.pop()
    if (!child) {
      try {
        child = new Worker(new URL('./lane.ts', import.meta.url), { type: 'module' })
      } catch {
        return
      }
      children.add(child)
    }
    const runner = child
    while (tasks.length) {
      if (paused) await yieldUI()
      const task = tasks.shift()
      if (!task) return
      active.add(task.id)
      send({ type: 'active', ids: [...active] })
      const completed = await new Promise<boolean>((done) => {
        runner.onmessage = ({ data }) => {
          if (data.type === 'ready') done(true)
          else if (data.type === 'progress')
            send(
              data,
              data.states.map((s) => s.buf.buffer as ArrayBuffer),
            )
          else send(data)
        }
        runner.onerror = (e) => {
          e.preventDefault()
          done(false)
        }
        runner.postMessage({ type: 'run', task, threads, reason, calibration })
      })
      active.delete(task.id)
      if (!completed) {
        runner.terminate()
        children.delete(runner)
        tasks.unshift(task)
        return
      }
    }
  }
  await Promise.all(Array.from({ length: threads }, lane))
}
async function execute(list: Task[], sweep: boolean, start?: State) {
  for (const tasks of groupTasks(list, sweep)) {
    const c = tasks[0].c
    try {
      const g = compile(c),
        max = Math.min(
          laneLimit(c, g),
          Math.max(1, Math.floor(limits.gpuProbe / Math.max(1, probeMemory(c, g)))),
          // Keep a conservative cap on simultaneous readbacks and device
          // allocations, even though validation shares one WASM workspace.
          Math.max(1, Math.floor(memoryBudget() / (g.bytes + g.probeBytes + 1e6))),
        )
      const possible = compatible(c) && max > 0
      if (c.backend === 'WebGPU' && !possible)
        throw Error(
          'WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid, Gaussian Dip, Fixed Dip, Band 0.75, Centered Dip, Centered Huber, Moment Balance, Rational Bend, Damped Bend or Identity. Choose Auto for WASM fallback.',
        )
      let desired =
        possible &&
        (c.backend === 'WebGPU' || (c.backend === 'Auto' && (tasks.length >= 4 || g.count >= 8192)))
      if (desired && !context && !noGPU) {
        try {
          context = await device()
          context.dev.lost.then(() => {
            context = undefined
            noGPU = true
          })
        } catch (error) {
          noGPU = true
          send({ type: 'fallback', message: String(error) })
          if (c.backend === 'WebGPU') throw error
        }
      }
      if (c.backend === 'WebGPU' && !context) throw Error('WebGPU unavailable. Select Auto or WASM.')
      const threads = sweep ? Math.min(cpuLimit(g), tasks.length) : 1
      let calibration: Profile['calibration']
      let reason =
        c.backend !== 'Auto'
          ? 'Manual selection'
          : !possible
            ? 'WASM required for this configuration'
            : !desired
              ? 'Small job'
              : 'WebGPU unavailable'
      if (desired && context && c.backend === 'Auto') {
        try {
          // Measure disposable, warm training steps. Preserve the real stream and optimizer state.
          // Cap calibration work for a very large model.
          if (g.count * c.batch < 40e6) {
            const count = Math.min(max, tasks.length, 4)
            calibration = await calibrate(context, c, g, count)
            desired =
              calibration.gpu < calibration.cpu / threads || (probeMemory(c, g) > 0 && g.count >= 8192)
            reason = desired ? 'Measured throughput and probe support' : 'Measured CPU throughput'
          } else reason = 'Large dense model'
        } catch (error) {
          desired = false
          reason = 'Calibration failed'
          send({ type: 'fallback', message: String(error) })
        }
      }
      if ((!desired || !context) && threads > 1 && typeof Worker !== 'undefined') {
        await pool(tasks, threads, reason, calibration)
        if (!tasks.length) continue
        reason = 'Nested workers unavailable'
      }
      while (tasks.length) {
        if (paused || !desired || !context) await yieldUI()
        if (c.backend === 'WebGPU' && !context) throw Error('WebGPU device was lost.')
        // Device loss can fire during an await. Choose the backend and dequeue
        // its matching batch size together so a CPU pass cannot drop GPU lanes.
        const gpuContext = desired ? context : undefined
        const group = tasks.splice(0, gpuContext ? max : 1)
        send({ type: 'active', ids: group.map((t) => t.id) })
        try {
          const options = { sweep, reason, start, calibration, threads: 1 }
          if (gpuContext) await trainGpu(gpuContext, group, options, gpuRuntime)
          else await cpu(group[0], options, runtime)
        } catch (e) {
          if (gpuContext && c.backend === 'Auto') {
            noGPU = true
            context = undefined
            send({ type: 'fallback', message: String(e) })
            for (const task of group) {
              send({ type: 'restart', id: task.id })
              try {
                await cpu(task, { sweep, start, reason: 'WebGPU fallback', threads: 1 }, runtime)
              } catch (error) {
                send({ type: 'error', ids: [task.id], message: String(error) })
              }
            }
          } else send({ type: 'error', ids: group.map((t) => t.id), message: String(e) })
        }
      }
    } catch (e) {
      send({ type: 'error', ids: tasks.map((t) => t.id), message: String(e) })
    }
  }
}
self.onmessage = async ({ data: d }: MessageEvent<TrainingRequest>) => {
  if (d.type === 'stop') {
    paused = false
    stopping = true
    return
  }
  if (d.type === 'pause') {
    if (stopping) return
    paused = d.value
    children.forEach((w) => w.postMessage(d))
    return
  }
  try {
    paused = false
    stopping = false
    const { list, priorityCount = 0, sweep, start } = d
    if (priorityCount) await execute(list.slice(0, priorityCount), sweep, start)
    await execute(list.slice(priorityCount), sweep, start)
  } catch (error) {
    send({ type: 'error', ids: d.list.map((r) => r.id), message: String(error) })
  } finally {
    for (const child of children) child.terminate()
    children.clear()
    send({ type: 'end' })
  }
}
