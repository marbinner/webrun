import { lrAt, type Config } from './config'
import { configAt, type Run } from './run'
import { horizon } from './timing'

export function supportsRatio(c: Config) {
  return c.optimizer === 'SGD' && !c.decay && c.momentum < 1 && !!c.probe
}
// Along a positive eigenmode, heavy-ball has characteristic polynomial
// z² - (1+β-ηλ)z + β. Its root reaches -1 at ηλ = 2(1+β).
export function ratio(c: Config, t: number, lambda?: number) {
  if (lambda == null || !Number.isFinite(lambda) || !supportsRatio(c) || t >= c.steps) return
  return (lrAt(c, t) * lambda) / (2 * (1 + c.momentum))
}
export function analyze(r: Run) {
  const ratios: (number | undefined)[] = [],
    rise: number[] = [],
    smooth: number[] = []
  let min = Infinity,
    first: number | undefined,
    event: number | undefined,
    peak: number | undefined,
    near = 0,
    probes = 0,
    increases = 0,
    biggest = 0,
    jump: number | undefined,
    window = 0
  for (const [i, row] of r.rows.entries()) {
    const { t, loss, lambda } = row
    const value = ratio(configAt(r, t), t, lambda)
    ratios[t] = value
    if (value != null) {
      probes++
      if (value >= 0.9 && value <= 1.1) near++
      if (value > 1) first ??= t
      if (peak == null || value > ratios[peak]!) peak = t
    }
    if (!Number.isFinite(loss)) continue
    min = Math.min(min, loss)
    if (min > 0) rise[t] = 100 * (loss / min - 1)
    if (min > 0 && loss >= min * 1.1) event ??= t
    window += loss
    if (i >= 10) window -= r.rows[i - 10].loss
    smooth[t] = window / Math.min(i + 1, 10)
    const change = loss - (r.rows[i - 1]?.loss ?? loss)
    if (change > 0) increases++
    if (change > biggest) {
      jump = t
      biggest = change
    }
  }
  const alarm = r.rows.find((m) => m.signal?.alarm)?.signal?.alarm
  const predicted = alarm?.changing.offset == null ? undefined : alarm.k + alarm.changing.offset
  const error =
    predicted !== undefined && event !== undefined && event <= alarm!.k + horizon
      ? predicted - event
      : undefined
  return {
    ratios,
    rise,
    smooth,
    first,
    peak,
    near: probes ? near / probes : undefined,
    increases,
    event,
    jump,
    alarm,
    predicted,
    error,
  }
}
export type Analysis = ReturnType<typeof analyze>
