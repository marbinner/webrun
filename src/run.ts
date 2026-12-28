import type { Profile } from './execution'
import { type Config, limits } from './config'
import type { Progress } from './protocol'
import type { State, Row } from './engine'
export type Run = {
  id: number
  c: Config
  rows: Row[]
  states: State[]
  legacy?: boolean
  profile?: Profile
  path: string
  ms: number
  done: boolean
  divergent: boolean
  error?: string
  parent?: number
  fork?: number
  cancelled?: boolean
  ancestry?: { stop: number; c: Config; path?: string }[]
}
export const last = (r: Run) => r.rows.at(-1)?.t ?? 0
export const runName = (id: number) => 'Run ' + String(id).padStart(2, '0')

export const rankings = ['Lowest validation loss', 'Highest accuracy']
// History and sweep tables use the same final measurements. Preserve input
// order for ties and keep unfinished trials below runs with a score.
export function rankRuns(runs: Run[], order: string) {
  if (!rankings.includes(order)) return runs
  function score(run: Run) {
    const row = run.rows.at(-1)
    const value = order === rankings[0] ? row?.val : row?.acc
    if (status(run) !== 'Completed' || value == null || !Number.isFinite(value)) return Infinity
    return order === rankings[0] ? value : -value
  }
  return [...runs].sort((a, b) => score(a) - score(b))
}
export function makeRun(id: number, c: Config): Run {
  return { id, c, rows: [], states: [], path: '', ms: 0, done: false, divergent: false }
}
export const status = (r: Run) =>
  r.error
    ? 'Error'
    : r.legacy
      ? 'Previous version'
      : r.divergent
        ? 'Diverged'
        : r.cancelled
          ? 'Stopped'
          : r.done
            ? 'Completed'
            : r.rows.length
              ? 'Running'
              : 'Queued'
// Configurations are immutable. A phase owns the update interval [start, stop).
// The state at a boundary is shared, but the next update uses the new policy.
export function phases(r: Run) {
  let start = 0
  return [
    ...(r.ancestry ?? []),
    { stop: r.cancelled ? (r.rows.at(-1)?.t ?? 0) : r.c.steps, c: r.c, path: r.path },
  ].map((a) => {
    const phase = { ...a, start }
    start = a.stop
    return phase
  })
}
export function configAt(r: Run, t: number) {
  return r.ancestry?.find((a) => t < a.stop)?.c ?? r.c
}
export function extendRun(r: Run, c: Config): Run {
  const stop = r.states.at(-1)?.t
  if (stop === undefined || stop !== r.rows.at(-1)?.t || c.steps <= stop)
    throw Error('A matching final checkpoint is required.')
  return {
    ...r,
    c,
    done: false,
    cancelled: false,
    error: undefined,
    ancestry: [...(r.ancestry ?? []), { stop, c: r.c, path: r.path }],
    rows: r.rows.slice(),
    states: r.states.map((s) => (s.monitor ? { t: s.t, buf: s.buf } : s)),
  }
}
export function combineProfile(before: Profile | undefined, current: Profile) {
  if (!before) return current
  const next = { ...current }
  for (const k of ['setup', 'record', 'wall', 'train', 'probe', 'validate'] as const)
    next[k] += before[k]
  next.reason = 'Continued from checkpoint'
  return next
}

export function forkRun(id: number, c: Config, parent: Run, from: State) {
  const r = makeRun(id, c)
  r.parent = parent.id
  r.fork = from.t
  r.ancestry = (parent.ancestry ?? []).filter((a) => a.stop <= from.t)
  if (from.t > 0 && r.ancestry.at(-1)?.stop !== from.t) {
    const phase = parent.ancestry?.find((a) => from.t < a.stop)
    r.ancestry.push({ stop: from.t, c: phase?.c ?? parent.c, path: phase?.path ?? parent.path })
  }
  r.rows = parent.rows.filter((m) => m.t < from.t)
  r.states = parent.states.filter((s) => s.t < from.t)

  return r
}

export function rememberRun(old: Run[], run: Run, traceBytes: number, parent?: Run) {
  let size = run.c.record === 'Full' ? traceBytes : Math.min(traceBytes, limits.checkpoints)
  const retained = old.filter((previous, i) => {
    size += previous.states.reduce(
      (sum, s) =>
        sum + s.buf.byteLength + (s.direction?.byteLength ?? 0) + 5 * (s.monitor?.q.byteLength ?? 0),
      0,
    )
    return previous === parent || (i < limits.recentRuns - 1 && size <= limits.recentHistory)
  })
  return [run, ...retained]
}

// An extension keeps the endpoint already measured by the previous run.
// A fork evaluates that same step under the new configuration.
export function restartRun(r: Run, start?: State, previous?: Run) {
  const boundary = start?.t ?? 0
  const retain = ({ t }: { t: number }) => (previous ? t <= boundary : t < boundary)
  r.rows = r.rows.filter(retain)
  r.states = r.states.filter(retain)
  r.done = false
  r.divergent = false
}

export function appendProgress(r: Run, d: Progress, previous?: Run) {
  const boundary = previous && last(previous)
  const duplicate = boundary !== undefined && d.rows[0]?.t === boundary
  r.rows.push(...(duplicate ? d.rows.slice(1) : d.rows))
  r.states.push(...(duplicate ? d.states.filter((s) => s.t !== boundary) : d.states))
  r.profile = combineProfile(previous?.profile, d.profile)
  r.path = d.path
  r.ms = d.ms + (previous?.ms ?? 0)
  r.done = d.done
  r.cancelled = d.cancelled
  r.divergent = d.divergent
}
