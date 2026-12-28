import { useState } from 'react'
import { ChevronRight, ListFilter, Search } from 'lucide-react'
import { fmt, elapsed } from '../format'
import { presetFor } from '../experiments'
import { Pick } from '../plots'
import { type Run, last, rankRuns, rankings, runName, status } from '../run'

export const names: Record<string, string> = {
  Moons: 'Two moons',
  Circles: 'Concentric circles',
  Spirals: 'Two spirals',
  XOR: 'XOR',
  Teacher: 'Teacher–student',
  MNIST: 'MNIST',
  'CIFAR-10': 'CIFAR-10',
  'Fashion-MNIST': 'Fashion-MNIST',
}
function runDescription({ c }: Run) {
  const title = presetFor(c)?.title ?? names[c.dataset]
  const model = title.includes(c.model) ? '' : ' · ' + c.model
  const size = ['Linear', 'Custom'].includes(c.model) ? '' : ' ' + c.depth + ' × ' + c.width
  return title + model + size
}

const sorts = ['Newest first', ...rankings]

export function RunList({
  runs,
  select,
  disabled,
  active,
}: {
  runs: Run[]
  select: (r: Run) => void
  disabled: boolean
  active?: number
}) {
  const [order, sort] = useState(sorts[0])
  const [query, search] = useState('')
  const terms = query.trim().toLowerCase().split(/\s+/)
  const tools = runs.length > 1
  const rows = rankRuns(runs, order)
    .map((r) => ({ r, title: runDescription(r) }))
    .filter(({ r, title }) => {
      if (!tools || !query) return true
      const c = r.c
      const text = [
        runName(r.id),
        status(r),
        title,
        c.dataset,
        names[c.dataset],
        c.activation,
        c.optimizer,
        c.precision,
        r.path,
        'seed ' + c.seed,
        c.lr,
      ]
        .join(' ')
        .toLowerCase()
      return terms.every((word) => text.includes(word))
    })
  return (
    <>
      {tools && (
        <div className="run-filters">
          <label className="run-search">
            <Search />
            <input
              type="search"
              aria-label="Search runs"
              placeholder="Search runs, models, seeds…"
              value={query}
              onChange={(e) => search(e.target.value)}
            />
          </label>
          <small>
            {rows.length} of {runs.length}
          </small>
          <span className="spacer" />
          <ListFilter />
          <Pick label="Sort runs" options={sorts} value={order} set={sort} />
        </div>
      )}
      {tools && !rows.length && (
        <p>
          No runs match your search.{' '}
          <button className="link" onClick={() => search('')}>
            Clear search
          </button>
        </p>
      )}
      <div className="runs">
        {rows.map(({ r, title }) => {
          const row = r.rows.at(-1)
          return (
            <button
              key={r.id}
              disabled={disabled}
              aria-current={r.id === active ? 'true' : undefined}
              onClick={() => select(r)}
            >
              <span>
                <b>{runName(r.id)}</b>
                {r.id === active && <span className="current-run">Current</span>}
                <small data-status={status(r)}>
                  {status(r)}
                  {r.parent ? ' · from #' + r.parent + ' at ' + r.fork : ''}
                </small>
              </span>
              <span>
                {title}
                <small>
                  {r.c.optimizer} · η {fmt(r.c.lr, 6)} · seed {r.c.seed}
                </small>
              </span>
              <span>
                {r.c.precision} · {last(r).toLocaleString()} steps
                <small>
                  {r.path} · {elapsed(r.ms)}
                </small>
              </span>
              <span className="run-score">
                <b className="mono">{fmt(row?.val)}</b>
                <small>Validation loss</small>
              </span>
              <span className="run-score">
                <b className="mono">{row?.acc == null ? '—' : fmt(row.acc * 100, 1) + '%'}</b>
                <small>Accuracy</small>
              </span>
              <ChevronRight />
            </button>
          )
        })}
      </div>
    </>
  )
}
