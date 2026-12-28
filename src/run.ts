import type { Profile } from './execution'
import { type Config, type Field, registry, lrAt } from './config'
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
export const runName = (id: number) => 'Run ' + String(id).padStart(2, '0')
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
export const elapsed = (ms: number) =>
  ms < 1000
    ? Math.round(ms) + ' ms'
    : ms < 60000
      ? (ms / 1000).toFixed(2) + ' s'
      : Math.floor(ms / 60000) + 'm ' + Math.floor((ms / 1000) % 60) + 's'
export function csv(runs: Run[]) {
  const keys = Object.keys(runs[0].c) as (keyof Config)[]
  const columns = [
    't',
    'loss',
    'val',
    'acc',
    'grad',
    'weight',
    'lambda',
    'residual',
    'iters',
    'stalled',
    'probePath',
  ] as const
  const quote = (s: unknown) =>
    typeof s === 'string' ? '"' + s.replaceAll('"', '""') + '"' : String(s ?? '')
  const lines = [
    ['run', 'status', 'backend', ...keys, ...columns, 'layer_norms', 'learning_rate'].join(','),
  ]
  for (const r of runs) {
    let start = '',
      previous: Config | undefined
    for (const m of r.rows) {
      const c = configAt(r, m.t)
      if (c !== previous) {
        start = [
          r.id,
          status(r),
          r.ancestry?.find((a) => m.t < a.stop)?.path ?? r.path,
          ...keys.map((k) => c[k]),
        ]
          .map(quote)
          .join(',')
        previous = c
      }
      lines.push(
        start +
          ',' +
          [
            ...columns.map((k) => m[k]),
            m.layers.join(' '),
            m.t < (r.cancelled ? r.rows.at(-1)!.t : r.c.steps) ? lrAt(c, m.t) : '',
          ].join(','),
      )
    }
  }
  return lines.join('\n')
}
export function summaryCSV(runs: Run[]) {
  const primary: Field[] = ['dataset', 'width', 'depth', 'lr', 'momentum', 'seed', 'precision']
  const axes = primary.concat(
    (Object.keys(registry) as Field[]).filter(
      (k) => !primary.includes(k) && runs.some((r) => r.c[k] !== runs[0].c[k]),
    ),
  )
  const labels = [
    'id',
    ...axes,
    'status',
    'backend_used',
    'step',
    'train_loss',
    'validation_loss',
    'validation_accuracy',
    'gradient_norm',
    'stalled_fraction',
    'elapsed_ms',
    'hessian_lambda_max',
    'lanczos_residual',
    'weight_norm',
    'probe_backend',
    'lanes',
    'workers',
  ]
  return [
    labels.join(','),
    ...runs.map((r) => {
      const t = r.rows.at(-1)
      return [
        r.id,
        ...axes.map((k) => r.c[k]),
        status(r),
        r.path,
        t?.t,
        t?.loss,
        t?.val,
        t?.acc,
        t?.grad,
        t?.stalled,
        r.ms,
        t?.lambda,
        t?.residual,
        t?.weight,
        t?.probePath,
        r.profile?.lanes,
        r.profile?.threads,
      ].join(',')
    }),
  ].join('\n')
}
export const worker = () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })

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
    states: r.states.slice(),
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
