import { useState } from 'react'
import { Check, RotateCcw, Search, X } from 'lucide-react'
import { usePreference } from '../preferences'
import { Modal } from '../ui'

const categories = [
  'Overview',
  'Training',
  'Validation',
  'Gradients',
  'Spectrum',
  'Updates',
  'Weights',
  'Precision',
  'Curvature',
  'Stability',
  'Activation',
] as const

export type PanelChoice = {
  id: string
  title: string
  summary: string
  group: (typeof categories)[number]
  defaultOn?: boolean
  keywords?: string
}
export type Choices = Record<string, boolean>
export const visible = (panel: PanelChoice, choices: Choices) =>
  choices[panel.id] ?? panel.defaultOn ?? false

// Save overrides so that a new run can offer its own experiment-specific panels.
export function usePanelSelection() {
  return usePreference<Choices>('webrun-panels', {}, (raw) => {
    const data = JSON.parse(raw)
    if (!data || typeof data !== 'object' || Array.isArray(data)) return {}
    return Object.fromEntries(
      Object.entries(data).filter(([, value]) => typeof value === 'boolean'),
    ) as Choices
  })
}

export function PanelPicker({
  panels,
  selection: [saved, save],
  close,
}: {
  panels: PanelChoice[]
  selection: ReturnType<typeof usePanelSelection>
  close: () => void
}) {
  const [draft, set] = useState(saved)
  const [query, search] = useState('')
  const [filter, choose] = useState('All panels')
  const groups = categories.filter((group) => panels.some((p) => p.group === group))
  const selected = panels.filter((p) => visible(p, draft))
  const filters = ['All panels', 'Selected', ...groups]
  const terms = query.toLowerCase().trim().split(/\s+/)
  const matches = (filter === 'Selected' ? selected : panels).filter((p) => {
    if (filter !== 'All panels' && filter !== 'Selected' && p.group !== filter) return false
    const text = [p.title, p.group, p.summary, p.keywords].join(' ').toLowerCase()
    return terms.every((term) => text.includes(term))
  })
  function updateFilter(next: string) {
    choose(next)
    search('')
  }
  function toggle(p: PanelChoice) {
    set({ ...draft, [p.id]: !visible(p, draft) })
  }
  return (
    <Modal name="Choose panels" wide close={close}>
      <div className="panel-picker">
        <aside aria-label="Panel categories">
          {filters.map((name) => (
            <button
              key={name}
              aria-label={name}
              aria-pressed={filter === name}
              onClick={() => updateFilter(name)}
            >
              {name}
              <span>
                {name === 'All panels'
                  ? panels.length
                  : name === 'Selected'
                    ? selected.length
                    : panels.filter((p) => p.group === name).length}
              </span>
            </button>
          ))}
        </aside>
        <div className="panel-catalog">
          <div className="panel-filters">
            <label>
              <Search size={16} />
              <input
                aria-label="Search panels"
                placeholder="Search panels"
                value={query}
                onChange={(e) => {
                  search(e.target.value)
                  choose('All panels')
                }}
              />
              {query && (
                <button className="icon" aria-label="Clear search" onClick={() => search('')}>
                  <X />
                </button>
              )}
            </label>
            <select
              aria-label="Panel category"
              value={filter}
              onChange={(e) => updateFilter(e.target.value)}
            >
              {filters.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </div>
          <div className="panel-list" key={filter + '/' + query}>
            {groups.map((name) => {
              const items = matches.filter((p) => p.group === name)
              return (
                items.length > 0 && (
                  <section key={name}>
                    <h3>{name}</h3>
                    <div>
                      {items.map((p) => (
                        <label key={p.id}>
                          <input
                            type="checkbox"
                            aria-label={p.title}
                            checked={visible(p, draft)}
                            onChange={() => toggle(p)}
                          />
                          <Check aria-hidden="true" size={16} />
                          <span>
                            <strong>{p.title}</strong>
                            <small>{p.summary}</small>
                          </span>
                        </label>
                      ))}
                    </div>
                  </section>
                )
              )
            })}
            {!matches.length && (
              <div className="panel-empty">
                <p>{query ? 'No panels match your search.' : 'No panels selected.'}</p>
                <button className="link" onClick={() => updateFilter('All panels')}>
                  Browse all panels
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
      <div className="dialog-footer panel-footer">
        <button
          className="link"
          onClick={() => {
            set({})
            updateFilter('All panels')
          }}
        >
          <RotateCcw />
          Restore defaults
        </button>
        <span role="status">{selected.length ? selected.length + ' selected' : 'Select a panel'}</span>
        <button
          className="primary"
          disabled={!selected.length}
          onClick={() => {
            save(draft)
            close()
          }}
        >
          Apply
        </button>
      </div>
    </Modal>
  )
}
