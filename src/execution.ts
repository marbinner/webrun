import { imageShape } from './images'
import { checked, type Config } from './config'
import type { Graph } from './graph'
import type { Row, State } from './engine'

export type TrainingOptions = {
  sweep: boolean
  reason: string
  threads: number
  start?: State
  calibration?: Profile['calibration']
}

export type Task = { id: number; c: Config; keep?: boolean; forkMinimum?: number }
export type Profile = {
  setup: number
  train: number
  validate: number
  probe: number
  record: number
  wall: number
  lanes: number
  threads: number
  reason: string
  probePath: string
  memory: number
  calibration?: { cpu: number; gpu: number }
}
export function profile(
  g: Graph,
  lanes: number,
  threads: number,
  reason: string,
  calibration?: Profile['calibration'],
): Profile {
  return {
    setup: 0,
    train: 0,
    validate: 0,
    probe: 0,
    record: 0,
    wall: 0,
    lanes,
    threads,
    reason,
    probePath: 'Off',
    // The GPU validates lanes sequentially in one host graph.
    memory: g.bytes + g.probeBytes,
    calibration,
  }
}
export function valid(row: Row) {
  return [row.loss, row.grad, row.val ?? 0, row.weight ?? 0].every(Number.isFinite)
}
// Use conservative budgets even when hardware memory reporting is unavailable.
export function memoryBudget() {
  const gb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 4
  return Math.min(384, Math.max(64, gb * 48)) * 1e6
}
export function cpuLimit(g: Graph) {
  return Math.max(
    1,
    Math.min(
      4,
      (navigator.hardwareConcurrency || 2) - 1,
      Math.floor(memoryBudget() / (g.bytes + g.probeBytes + g.count * 16 + 4e6)),
    ),
  )
}

// Tasks in a batch share the graph layout, kernels and observation schedule.
// Seeds, datasets, learning rates and momentum can vary between lanes.
export function groupTasks(list: Task[], sweep: boolean) {
  const groups = new Map<string, Task[]>()
  for (const task of list) {
    const c = checked(task.c)
    const key = JSON.stringify([
      imageShape(c) ? [c.dataset, c.resolution, c.dataSeed] : null,
      c.timing,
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
      c.model === 'Custom' ? c.graph : null,
      c.loss === 'Custom' ? c.objective : null,
      c.optimizer === 'Custom' ? c.update : null,
    ])
    const group = groups.get(key) ?? []
    group.push({ ...task, c: sweep ? { ...c, record: 'Replay' } : c })
    groups.set(key, group)
  }
  return groups.values()
}
