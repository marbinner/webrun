import { type Config, type Field, registry, lrAt } from './config'
import { analyze, ratio } from './stability'
import { type Run, configAt, status } from './run'

export function download(name: string, content: string | Blob) {
  const a = document.createElement('a'),
    url = URL.createObjectURL(
      content instanceof Blob ? content : new Blob([content], { type: 'text/plain' }),
    )
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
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
    [
      'run',
      'status',
      'backend',
      ...keys,
      ...columns,
      'edge_ratio',
      'mode_growth',
      'mode_cosine',
      'implied_fraction',
      'alarm_step',
      'forecast_step',
      'layer_norms',
      'learning_rate',
    ].join(','),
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
            ratio(c, m.t, m.lambda),
            m.signal?.r,
            m.signal?.cos,
            m.signal?.fraction,
            m.signal?.alarm?.k,
            m.signal?.alarm?.changing.offset == null ? '' : m.t + m.signal.alarm.changing.offset,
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
    'peak_edge_ratio',
    'near_edge_percent',
    'first_10pct_rise',
    'alarm_step',
    'forecast_step',
    'forecast_minus_observed',
  ]
  return [
    labels.join(','),
    ...runs.map((r) => {
      const t = r.rows.at(-1)
      const study = analyze(r)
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
        study.peak == null ? undefined : study.ratios[study.peak],
        study.near == null ? undefined : 100 * study.near,
        study.event,
        study.alarm?.k,
        study.predicted,
        study.error,
      ].join(',')
    }),
  ].join('\n')
}
