import type { Config } from './config'
import type { Row } from './engine'
import type { Graph } from './graph'

export type Task = { id: number; c: Config; keep?: boolean }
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
    memory: (g.bytes + g.probeBytes) * lanes,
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
