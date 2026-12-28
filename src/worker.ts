import { type Config, checked } from './config'
import { machine, interval, type Row, type State, type Machine } from './engine'
import { compile } from './graph'
import { compatible, device, GpuBatch, laneLimit, type GPUContext } from './gpu'

const send = (message: unknown, transfer: Transferable[] = []) => self.postMessage(message, { transfer })
const wait = (ms = 0) => new Promise<void>((r) => setTimeout(r, ms))
let paused = false,
  context: GPUContext | undefined,
  noGPU = false,
  token = 0
async function yieldUI() {
  await wait()
  while (paused) await wait(35)
}
interface Task {
  id: number
  c: Config
}
function valid(row: Row) {
  return (
    Number.isFinite(row.loss) &&
    Number.isFinite(row.grad) &&
    Number.isFinite(row.val ?? 0) &&
    Number.isFinite(row.weight ?? 0)
  )
}
async function cpu({ id, c }: Task, sweep: boolean, start?: State) {
  const eng = await machine(c)
  if (start) eng.load(start)
  const stride = interval(c, eng.graph),
    t0 = start?.t ?? 0
  const now = performance.now()
  let last = now,
    rows: Row[] = [],
    states: State[] = [],
    stalled = 0
  const path = c.precision === 'FP64' ? 'WASM · FP64' : 'WASM'
  for (let t = t0; t <= c.steps; t++) {
    if (!sweep && (t === t0 || t === c.steps || t % stride === 0)) states.push(eng.state(t))
    const row = eng.row(t, stalled)
    if (valid(row)) await eng.extra(row)
    rows.push(row)
    const divergent = !valid(row),
      done = divergent || t === c.steps
    if (!done) stalled = eng.update(t)
    if (done || performance.now() - last > 50 || (!sweep && t === t0)) {
      if (done || !sweep) {
        send(
          { type: 'progress', id, rows, states, path, done, divergent, ms: performance.now() - now },
          states.map((s) => s.buf.buffer as ArrayBuffer),
        )
        rows = []
        states = []
      }
      await yieldUI()
      last = performance.now()
    }
    if (done) break
  }
}
async function gpu(tasks: Task[], sweep: boolean, start?: State) {
  const c = tasks[0].c,
    begin = performance.now(),
    path = 'WebGPU'
  const machines = await Promise.all(tasks.map((r) => machine(r.c)))
  const states = machines.map((m) => start ?? m.state(0))
  const engine = new GpuBatch(
    context!,
    tasks.map((t) => t.c),
    machines[0].graph,
    states,
  )
  let t = states[0].t
  const stride = c.record === 'Full' ? 1 : Math.max(8, interval(c, machines[0].graph))
  const history: Row[][] = tasks.map(() => []),
    failed = new Set<number>(),
    stalled = tasks.map(() => 0)
  const pending = tasks.map(() => ({}) as Row)
  try {
    while (t <= c.steps) {
      const checkpoint = t === c.steps || t % stride === 0 || t === (start?.t ?? 0)
      for (const [i, m] of machines.entries()) {
        if (failed.has(i)) continue
        if (t === c.steps || t % c.valid === 0 || (c.probe && t % c.probe === 0)) {
          m.load(states[i])
          const row = t === c.steps ? m.row(t, stalled[i]) : ({ t } as Row)
          await m.extra(row)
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
      const result = t < c.steps ? await engine.advance(t, end - t, !!needs(end)) : null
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
        const done = t === c.steps || bad !== -1
        const record = !sweep && checkpoint ? [states[i]] : []
        history[i].push(...rows)
        if (done || !sweep) {
          send(
            {
              type: 'progress',
              id: task.id,
              rows: history[i],
              states: record,
              path,
              done,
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
      if (t === c.steps || failed.size === tasks.length) break
      t = end
      await yieldUI()
    }
  } finally {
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
        max = Math.min(laneLimit(c, g), Math.max(1, Math.floor(200e6 / (g.bytes + g.probeBytes))))
      const possible = compatible(c) && max > 0
      if (c.backend === 'WebGPU' && !possible)
        throw Error(
          'WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid or Identity. Choose Auto for WASM fallback.',
        )
      const desired =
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
      while (tasks.length) {
        const group = tasks.splice(0, desired && context ? max : 1)
        await yieldUI()
        send({ type: 'active', ids: group.map((t) => t.id) })
        try {
          if (desired && context) await gpu(group, sweep, start)
          else await cpu(group[0], sweep, start)
        } catch (e) {
          if (desired && c.backend === 'Auto') {
            noGPU = true
            context = undefined
            send({ type: 'fallback', message: String(e) })
            for (const task of group) {
              send({ type: 'restart', id: task.id })
              await cpu(task, sweep, start)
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
  if (d.type === 'pause') {
    paused = d.value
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
    if (d.prioritize) await execute(d.list.slice(0, 48), d.sweep, d.start, false)
    await execute(d.prioritize ? d.list.slice(48) : d.list, d.sweep, d.start)
  } catch (error) {
    send({ type: 'error', ids: d.list.map((r: Task) => r.id), message: String(error) })
    send({ type: 'end' })
  }
}
