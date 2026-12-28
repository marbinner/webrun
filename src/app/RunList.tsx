import { ChevronRight } from 'lucide-react'
import { fmt, elapsed } from '../format'
import { presetFor } from '../experiments'
import { type Run, runName, status } from '../run'

export const names: Record<string, string> = {
  Moons: 'Two moons',
  Circles: 'Concentric circles',
  Spirals: 'Two spirals',
  XOR: 'XOR',
  Teacher: 'Teacher–student',
}
export function RunList({
  runs,
  select,
  disabled,
}: {
  runs: Run[]
  select: (r: Run) => void
  disabled: boolean
}) {
  return (
    <div className="runs">
      {runs.map((r) => (
        <button key={r.id} disabled={disabled} onClick={() => select(r)}>
          <div>
            <b>{runName(r.id)}</b>
            <small>
              {status(r)}
              {r.parent ? ' · from #' + r.parent + ' at ' + r.fork : ''}
            </small>
          </div>
          <div>
            {presetFor(r.c)?.title ?? names[r.c.dataset]} · {r.c.model} {r.c.depth} × {r.c.width}
            <small>
              {r.c.optimizer} · η {fmt(r.c.lr, 6)} · seed {r.c.seed}
            </small>
          </div>
          <div>
            {r.c.precision}
            <small>
              {r.path} · {elapsed(r.ms)}
            </small>
          </div>
          <div>
            {fmt(r.rows.at(-1)?.val)}
            <small>Validation loss</small>
          </div>
          <ChevronRight />
        </button>
      ))}
    </div>
  )
}
