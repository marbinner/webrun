import { cpu } from './cpu'
import { valid, profile, memoryBudget, cpuLimit, type Task, type Profile } from './execution'
import { createProbe, probeMemory } from './curvature'
import { checked } from './config'
import { machine, interval, type Row, type State, type Machine } from './engine'
import { compile } from './graph'
import { compatible, device, GpuBatch, laneLimit, type GPUContext } from './gpu'

const send = (message: unknown, transfer: Transferable[] = []) => self.postMessage(message, { transfer })
const wait = (ms = 0) => new Promise<void>((r) => setTimeout(r, ms))
let paused = false,
  stopping = false,
  context: GPUContext | undefined,
  noGPU = false,
  token = 0
async function yieldUI() {
  await wait()
  while (paused) await wait(35)
}
const children = new Set<Worker>()
async function pool(
  tasks: Task[],
  threads: number,
  reason: string,
  calibration?: Profile['calibration'],
) {
  const active = new Set<number>()
  async function lane() {
    let child: Worker
    try {
      child = new Worker(new URL('./lane.ts', import.meta.url), { type: 'module' })
    } catch {
      return
    }
    children.add(child)
    try {
      while (tasks.length) {
        if (paused) await yieldUI()
        const task = tasks.shift()
        if (!task) return
        active.add(task.id)
        send({ type: 'active', ids: [...active] })
        const completed = await new Promise<boolean>((done) => {
          child.onmessage = ({ data }) => {
            if (data.type === 'ready') done(true)
            else send(data)
          }
          child.onerror = (e) => {
            e.preventDefault()
            done(false)
          }
          child.postMessage({ task, threads, reason, calibration })
        })
        active.delete(task.id)
        if (!completed) {
          tasks.unshift(task)
          return
        }
      }
    } finally {
      child.terminate()
      children.delete(child)
    }
  }
  await Promise.all(Array.from({ length: threads }, lane))
}
async function gpu(
  tasks: Task[],
  sweep: boolean,
  reason: string,
  start?: State,
  calibration?: Profile['calibration'],
) {
  const c = tasks[0].c,
    begin = performance.now(),
    path = 'WebGPU'
  const machines = await Promise.all(tasks.map((r) => machine(r.c)))
  const stats = profile(machines[0].graph, tasks.length, 1, reason, calibration)
  const states = machines.map((m) => (start ? { t: start.t, buf: start.buf.slice() } : m.state(0)))
  const engine = new GpuBatch(
    context!,
    tasks.map((t) => t.c),
    machines[0].graph,
    states,
  )
  let t = states[0].t
  const stride = c.record === 'Full' ? 1 : Math.max(8, interval(c, machines[0].graph))
  const initial = states.slice()
  const history: Row[][] = tasks.map(() => []),
    failed = new Set<number>(),
    stalled = tasks.map(() => 0)
  const pending = tasks.map(() => ({}) as Row)
  let probe: Awaited<ReturnType<typeof createProbe>> | undefined
  try {
    if (
      probeMemory(c, machines[0].graph) > 0 &&
      probeMemory(c, machines[0].graph) * tasks.length <= 110e6
    ) {
      probe = await createProbe(
        context!,
        tasks.map((t) => t.c),
        machines[0].graph,
        engine.state,
      )
    }
    stats.setup = performance.now() - begin
    while (t <= c.steps) {
      const cancelled = stopping && !sweep && t < c.steps
      const final = cancelled || t === c.steps
      if (cancelled && states[0].t !== t) states[0] = await engine.snapshot(t)
      const checkpoint = final || t % stride === 0 || t === (start?.t ?? 0)
      const wantProbe = c.probe && (final || t % c.probe === 0)
      let phase = performance.now()
      const curvature = probe && wantProbe ? await probe.run(machines[0]) : undefined
      if (curvature) {
        stats.probePath = 'WebGPU'
        stats.probe += performance.now() - phase
      }
      for (const [i, m] of machines.entries()) {
        if (failed.has(i)) continue
        if (final || t % c.valid === 0 || (c.probe && t % c.probe === 0)) {
          phase = performance.now()
          if (final || t % c.valid === 0 || !probe) m.load(states[i])
          stats.record += performance.now() - phase
          phase = performance.now()
          const row = final ? m.row(t, stalled[i]) : ({ t } as Row)
          stats.train += performance.now() - phase
          await m.extra(row, !!probe, stats, final)
          if (curvature) Object.assign(row, curvature[i])
          pending[i] = row
        }
      }
      let end = Math.min(c.steps, t + 16)
      const needs = (v: number) =>
        v === c.steps ||
        v % c.valid === 0 ||
        (c.probe && v % c.probe === 0) ||
        (!sweep && v % stride === 0)
      for (let j = t + 1; j < end; j++)
        if (needs(j)) {
          end = j
          break
        }
      phase = performance.now()
      const result = !final
        ? await engine.advance(
            t,
            end - t,
            end === c.steps ||
              end % c.valid === 0 ||
              (!probe && !!c.probe && end % c.probe === 0) ||
              (!sweep && end % stride === 0),
          )
        : null
      stats.train += performance.now() - phase
      stats.wall = performance.now() - begin
      for (const [i, task] of tasks.entries()) {
        if (failed.has(i)) continue
        const rows = result ? result[i].rows : [pending[i]]
        if (result) Object.assign(rows[0], pending[i])
        pending[i] = {} as Row
        if (result)
          for (const row of rows) {
            const curr = row.stalled
            row.stalled = stalled[i]
            stalled[i] = curr
          }
        const bad = rows.findIndex((r) => !valid(r))
        if (bad !== -1) {
          rows.splice(bad + 1)
          failed.add(i)
        }
        const done = final || bad !== -1
        const record = sweep
          ? task.keep && done && bad === -1
            ? [initial[i], states[i]]
            : []
          : checkpoint
            ? [states[i]]
            : []
        history[i].push(...rows)
        if (done || !sweep) {
          send(
            {
              type: 'progress',
              profile: stats,
              id: task.id,
              rows: history[i],
              states: record,
              path,
              done,
              cancelled,
              divergent: bad !== -1,
              ms: performance.now() - begin,
              lanes: tasks.length,
            },
            record.map((x) => x.buf.buffer as ArrayBuffer),
          )
          history[i] = []
        }
        if (result?.[i].state) states[i] = result[i].state!
      }
      if (final || failed.size === tasks.length) break
      t = end
      await yieldUI()
    }
  } finally {
    probe?.destroy()
    engine.destroy()
  }
}
async function execute(list: Task[], sweep: boolean, start?: State, last = true) {
  const groups = new Map<string, Task[]>()
  for (const task of list) {
    const c = checked(task.c)
    task.c = sweep ? { ...c, record: 'Replay' } : c
    const key = JSON.stringify([
      c.backend,
      c.model,
      c.depth,
      c.width,
      c.activation,
      c.batch,
      c.steps,
      c.precision,
      c.loss,
      c.optimizer,
      c.probe,
      c.probeSize,
      c.valid,
      c.size,
      c.iters,
      c.probeFormat,
      c.gradFormat,
      c.actFormat,
    ])
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key)!.push(task)
  }
  for (const tasks of groups.values()) {
    const c = tasks[0].c
    try {
      const g = compile(c),
        max = Math.min(
          laneLimit(c, g),
          Math.max(1, Math.floor(110e6 / Math.max(1, probeMemory(c, g)))),
          Math.max(1, Math.floor(memoryBudget() / (g.bytes + g.probeBytes + 1e6))),
        )
      const possible = compatible(c) && max > 0
      if (c.backend === 'WebGPU' && !possible)
        throw Error(
          'WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid or Identity. Choose Auto for WASM fallback.',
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
            const trial = await machine(c)
            const test = new GpuBatch(
              context,
              Array.from({ length: count }, () => c),
              g,
              Array.from({ length: count }, () => trial.state(0)),
            )
            try {
              trial.grad(0)
              trial.update(0)
              await test.advance(0, 1, false)
              const amount = Math.min(c.steps, g.count * c.batch > 1e6 ? 2 : 6)
              let t0 = performance.now()
              for (let t = 0; t < amount; t++) {
                trial.grad(t)
                trial.update(t)
              }
              const cpuMs = (performance.now() - t0) / amount
              t0 = performance.now()
              await test.advance(0, amount, false)
              const gpuMs = (performance.now() - t0) / (amount * count)
              calibration = { cpu: cpuMs, gpu: gpuMs }
              desired =
                gpuMs < cpuMs / threads || (!!c.probe && c.probeFormat !== 'FP64' && g.count >= 8192)
              reason = desired ? 'Measured throughput and probe support' : 'Measured CPU throughput'
            } finally {
              test.destroy()
            }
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
        if (c.backend === 'WebGPU' && !context) throw Error('WebGPU device was lost.')
        const group = tasks.splice(0, desired && context ? max : 1)
        await yieldUI()
        send({ type: 'active', ids: group.map((t) => t.id) })
        try {
          if (desired && context) await gpu(group, sweep, reason, start, calibration)
          else await cpu(group[0], sweep, send, yieldUI, reason, 1, start, calibration, () => stopping)
        } catch (e) {
          if (desired && c.backend === 'Auto') {
            noGPU = true
            context = undefined
            send({ type: 'fallback', message: String(e) })
            for (const task of group) {
              send({ type: 'restart', id: task.id })
              try {
                await cpu(
                  task,
                  sweep,
                  send,
                  yieldUI,
                  'WebGPU fallback',
                  1,
                  start,
                  undefined,
                  () => stopping,
                )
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
  if (last) send({ type: 'end' })
}
let cached: { key: string; m: Machine } | undefined
self.onmessage = async ({ data: d }) => {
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
  if (d.type === 'view' || d.type === 'fork') {
    const current = ++token
    try {
      const key = JSON.stringify(d.c)
      if (!cached || cached.key !== key) cached = { key, m: await machine(checked(d.c)) }
      if (current !== token) return
      const m = cached.m
      const start = d.start ?? m.state(0)
      const result = m.inspect(start, d.t, d.id, d.path, d.surface, d.edges)
      if (d.type === 'fork') send({ type: 'fork', state: m.state(d.t), key: d.key })
      else {
        // Inspector outputs are detached copies, independent of the WebAssembly heap.
        const buffers = [
          result.v,
          result.g,
          result.master,
          result.m,
          result.s,
          result.surface,
          ...(result.operands ?? []),
          ...result.edges.map((e) => e.value),
        ]
        send(
          { type: 'view', result, key: d.key },
          buffers.flatMap((b) => (b ? [b.buffer as ArrayBuffer] : [])),
        )
      }
    } catch (error) {
      send({ type: 'inspectError', message: String(error), key: d.key })
    }
    return
  }
  try {
    paused = false
    stopping = false
    if (d.prioritize) await execute(d.list.slice(0, 48), d.sweep, d.start, false)
    await execute(d.prioritize ? d.list.slice(48) : d.list, d.sweep, d.start)
  } catch (error) {
    send({ type: 'error', ids: d.list.map((r: Task) => r.id), message: String(error) })
    send({ type: 'end' })
  }
}
