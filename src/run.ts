import { type Config, type Field, registry } from './config'
import type { State, Row } from './engine'
export type Run = {
  id: number
  c: Config
  rows: Row[]
  states: State[]
  path: string
  ms: number
  done: boolean
  divergent: boolean
  error?: string
  parent?: number
  fork?: number
  cancelled?: boolean
  ancestry?: { stop: number; c: Config }[]
}
export const runName = (id: number) => 'Run ' + String(id).padStart(2, '0')
export function makeRun(id: number, c: Config): Run {
  return { id, c, rows: [], states: [], path: '', ms: 0, done: false, divergent: false }
}
export const status = (r: Run) =>
  r.error
    ? 'Error'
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
  ] as const
  const quote = (s: unknown) =>
    typeof s === 'string' ? '"' + s.replaceAll('"', '""') + '"' : String(s ?? '')
  const lines = [['run', 'status', 'backend', ...keys, ...columns, 'layer_norms'].join(',')]
  for (const r of runs) {
    const start = [r.id, status(r), r.path, ...keys.map((k) => r.c[k])].map(quote).join(',')
    for (const m of r.rows)
      lines.push(start + ',' + [...columns.map((k) => m[k]), m.layers.join(' ')].join(','))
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
      ].join(',')
    }),
  ].join('\n')
}
export const worker = () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
