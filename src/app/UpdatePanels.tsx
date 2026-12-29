import { useMemo, useState, type ComponentProps } from 'react'
import { type Graph, compile } from '../graph'
import { symbolFor } from '../observables'
import { Plot, Pick, Options, amber, mint, purple, blue } from '../plots'
import { last, runName, type Run } from '../run'
import { useTrace, type Trace } from './useTrace'

type Cursor = Pick<ComponentProps<typeof Plot>, 't' | 'steps' | 'select' | 'hover' | 'onHover'>

function diagnostics(x: string) {
  const u = 'stored_update(' + x + ')'
  const g = 'grad(' + x + ')'
  return [
    { name: 'Update κ', expr: 'condition_number(' + u + ')' },
    { name: 'Gradient κ', expr: 'condition_number(' + g + ')' },
    { name: 'Update rank', expr: 'stable_rank(' + u + ')' },
    { name: 'Gradient rank', expr: 'stable_rank(' + g + ')' },
    { name: 'Update dimensions', expr: 'numerical_rank(' + u + ')' },
    { name: 'Gradient dimensions', expr: 'numerical_rank(' + g + ')' },
    { name: 'Descent alignment', expr: '-cosine(' + g + ', ' + u + ')' },
    { name: 'Relative step', expr: 'norm(' + u + ') / norm(' + x + ')' },
    { name: 'Update norm', expr: 'norm(' + u + ')' },
    { name: 'Update density', expr: 'fraction(' + u + ')' },
  ]
}
const rankOptions = ['Stable rank', 'Numerical rank']
const stepInfo = {
  'Descent alignment':
    'Cosine of the stored update and the negative gradient. +1 follows steepest descent, 0 is orthogonal and −1 points uphill. Undefined when either is zero.',
  'Relative step':
    'Frobenius norm of the stored change divided by the norm of the weights just before the step. Undefined for zero weights.',
  'Update norm': 'Frobenius norm of the stored change in the selected matrix.',
  'Update density':
    'Fraction of matrix entries that changed in storage, including the effect of rounding.',
}
export function useUpdatePanels(g: Graph, r: Run, other: Run | undefined, cursor: Cursor) {
  const matrices = useMemo(() => g.params.filter((p) => !/^b\d+$/.test(p.name)), [g])
  const [selected, choose] = useState('')
  const [rank, setRank] = useState(rankOptions[0])
  const [step, setStep] = useState('Descent alignment')
  const p =
    matrices.find((m) => symbolFor(m) === selected) ??
    matrices.find((m) => m.rows === m.cols && m.rows > 1) ??
    matrices[0]
  const x = p ? symbolFor(p) : ''
  const metrics = useMemo(() => (x ? diagnostics(x) : []), [x])
  const matched = useMemo(
    () => (other && compile(other.c).params.some((m) => symbolFor(m) === x) ? other : undefined),
    [other, x],
  )
  // A matrix and its gradient each need one SVD per sample. Keep the
  // automatic replay small even for wide image models. Pinned metrics
  // support a custom stride when a denser trace is needed.
  const cost = p ? Math.min(p.rows, p.cols) * p.rows * p.cols : 0
  const samples = Math.max(4, Math.min(50, Math.floor(8e6 / Math.max(1, cost))))
  const stride = Math.max(1, Math.ceil(Math.max(last(r), matched ? last(matched) : 0) / samples))
  const trace = useTrace(r, metrics, stride, true, true)
  const ref = useTrace(matched, metrics, stride, true, true)
  if (!p) return []
  const matrix = matrices.map(symbolFor)
  const stepIndex = 6 + Object.keys(stepInfo).indexOf(step)
  const rankIndex = rank === 'Stable rank' ? 2 : 4
  const plots = [
    {
      id: 'condition',
      title: 'Condition number',
      index: 0,
      pair: true,
      color: amber,
      info: 'κ₂ = σmax / σmin. High values indicate very uneven scaling. Triangles mark rank-deficient matrices (∞). A zero matrix has undefined κ. The singular-value cutoff is σmax × the longer dimension × FP64 epsilon.',
    },
    {
      id: 'rank',
      title: rank,
      index: rankIndex,
      pair: true,
      color: mint,
      info:
        rankIndex === 2
          ? 'Sum of squared singular values divided by the largest squared singular value. Near 1 means one direction dominates. Undefined for a zero matrix.'
          : 'Number of singular values above σmax × the longer dimension × FP64 epsilon.',
      options: <Options label="Rank metric" options={rankOptions} value={rank} select={setRank} />,
    },
    {
      id: 'step-quality',
      title: step,
      index: stepIndex,
      pair: false,
      color: blue,
      info: stepInfo[step as keyof typeof stepInfo],
      options: (
        <Options label="Update metric" options={Object.keys(stepInfo)} value={step} select={setStep} />
      ),
    },
  ]
  const detail =
    ' ' +
    x +
    ' · ' +
    p.rows +
    ' × ' +
    p.cols +
    '. At step t, ΔW is the stored change from t−1 to t and ∇W is the raw gradient used for that update. Sampled after training about every ' +
    stride +
    ' step' +
    (stride === 1 ? '' : 's') +
    '. Consecutive checkpoints give exact changes. Missing steps and gradients replay in WASM and can differ from WebGPU.' +
    (matched ? ' Comparing stored updates across runs.' : '')
  return plots.map(({ id, title, index, color, info, pair, options }) => {
    const line = (source: Trace | undefined, i: number, name: string, color: string, dash = false) => ({
      name,
      color,
      dash,
      ys: source?.data[i]?.ys ?? [],
    })
    const series = [line(trace, index, matched ? runName(r.id) : pair ? 'ΔW' : x, color)]
    if (matched) series.push(line(ref, index, runName(matched.id), purple, true))
    else if (pair) series.push(line(trace, index + 1, '∇W', purple, true))
    const error = trace?.error || trace?.data[index]?.error || ref?.error || ref?.data[index]?.error
    const percent = Math.min(trace?.percent ?? 0, matched ? (ref?.percent ?? 0) : 100)
    const status = error
      ? 'Unavailable'
      : !r.done && !r.cancelled
        ? 'After training'
        : !r.states.length || last(r) < 1
          ? 'No updates'
          : percent < 100
            ? 'Computing ' + Math.floor(percent) + '%'
            : other && !matched
              ? 'No match'
              : undefined
    return {
      id,
      content: (
        <Plot
          {...cursor}
          title={title}
          info={info + detail + (error ? ' ' + error : '')}
          series={series}
          initialLog={id === 'condition'}
          emptyLabel={status}
          annotation={status && <span className="subtle">{status}</span>}
          action={
            <>
              <Pick label={title + ' matrix'} value={x} set={choose} options={matrix} />
              {options}
            </>
          }
        />
      ),
    }
  })
}
