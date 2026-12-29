import {
  createContext,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type PointerEvent,
} from 'react'
import { ChevronDown, ChevronRight, Grid2x2, GripVertical } from 'lucide-react'
import { usePreference } from './preferences'

type Size = [columns: number, rows: number]
type Layout = { order: string[]; closed: string[]; sizes: Record<string, Size> }
const unit: Size = [1, 1]
const maxColumns = 4,
  maxRows = 3
const solo: Size = [maxColumns, 2]
function validSize(size: unknown): size is Size {
  return (
    Array.isArray(size) &&
    size.length === 2 &&
    size.every((v, index) => Number.isInteger(v) && v >= 1 && v <= (index ? maxRows : maxColumns))
  )
}
type Item = { id: string; content: ReactNode }
const Tile = createContext<{
  closed: boolean
  size: Size
  resize: (size: Size) => void
  toggle: () => void
  move: (offset: number) => void
  start: (e: PointerEvent<HTMLButtonElement>, title: string) => void
} | null>(null)
export const useTile = () => useContext(Tile)

export function PanelSize({ title }: { title: string }) {
  const tile = useTile()
  const id = useId()
  const popup = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const [hover, highlight] = useState<Size>()
  const [columns, setColumns] = useState(1)
  if (!tile || tile.closed) return null
  const [w, h] = hover ?? tile.size
  const resized = tile.size[0] !== 1 || tile.size[1] !== 1
  return (
    <>
      <button
        className={'icon panel-size' + (resized ? ' sized' : '')}
        aria-label={'Resize ' + title}
        title={'Resize ' + title + ' · ' + tile.size.join(' × ')}
        popoverTarget={id}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect()
          const el = popup.current!
          setColumns(Number(getComputedStyle(e.currentTarget).getPropertyValue('--columns')) || 1)
          el.style.left = Math.max(8, Math.min(innerWidth - 204, rect.right - 196)) + 'px'
          el.style.top =
            Math.max(8, rect.bottom + 180 > innerHeight ? rect.top - 180 : rect.bottom + 5) + 'px'
        }}
      >
        <Grid2x2 />
      </button>
      <div
        id={id}
        popover="auto"
        ref={popup}
        className="size-picker"
        role="group"
        aria-label={'Size of ' + title}
        onToggle={(e) => {
          setOpen(e.newState === 'open')
          highlight(undefined)
        }}
      >
        {open && (
          <>
            <div>
              Panel size{' '}
              <strong>
                {w} × {h}
              </strong>
            </div>
            <div
              className="size-grid"
              style={{ gridTemplateColumns: 'repeat(' + maxColumns + ', 1fr)' }}
              onPointerLeave={() => highlight(undefined)}
            >
              {Array.from({ length: maxRows * maxColumns }, (_, i) => {
                const x = (i % maxColumns) + 1,
                  y = Math.floor(i / maxColumns) + 1
                return (
                  <button
                    key={i}
                    aria-label={x + ' × ' + y}
                    aria-pressed={tile.size[0] === x && tile.size[1] === y}
                    className={x <= w && y <= h ? 'lit' : ''}
                    onPointerEnter={() => highlight([x, y])}
                    onFocus={() => highlight([x, y])}
                    onClick={() => {
                      popup.current?.hidePopover()
                      tile.resize([x, y])
                    }}
                  />
                )
              })}
            </div>
            <small>
              {w > columns
                ? 'Fits ' + columns + (columns === 1 ? ' column' : ' columns') + ' here'
                : 'Columns × rows'}
            </small>
          </>
        )}
      </div>
    </>
  )
}
export function PanelControls({ title }: { title: string }) {
  const tile = useTile()
  if (!tile) return null
  return (
    <>
      <button
        className="icon grip"
        aria-label={'Move ' + title}
        title="Drag to reorder or use arrow keys"
        onPointerDown={(e) => tile.start(e, title)}
        onKeyDown={(e) => {
          const offset = (
            { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 } as Record<string, number>
          )[e.key]
          if (offset) {
            e.preventDefault()
            e.stopPropagation()
            tile.move(offset)
          }
        }}
      >
        <GripVertical />
      </button>
      <button
        className="icon fold"
        aria-expanded={!tile.closed}
        title={(tile.closed ? 'Open ' : 'Collapse ') + title}
        onClick={tile.toggle}
      >
        {tile.closed ? <ChevronRight /> : <ChevronDown />}
      </button>
    </>
  )
}
const empty: Layout = { order: [], closed: [], sizes: {} }
export function Board({ items, name }: { items: Item[]; name: string }) {
  const key = 'webrun-layout-' + name
  const [layout, update] = usePreference<Layout>(key, empty, (raw) => {
    const value = JSON.parse(raw)
    if (!Array.isArray(value?.order) || !Array.isArray(value.closed)) return empty
    const sizes = Object.fromEntries(
      Object.entries(value.sizes ?? {}).filter(([, size]) => validSize(size)),
    ) as Record<string, Size>
    return { order: value.order, closed: value.closed, sizes }
  })
  const ids = items.map((i) => i.id)
  const all = Array.from(new Set([...layout.order, ...ids]))
  const order = all.filter((id) => ids.includes(id))
  const dashboard = name !== 'metric-grid'
  const balanced =
    dashboard &&
    ids.length <= 6 &&
    ids.every((id) => !layout.sizes[id] || layout.sizes[id].every((n) => n === 1))
  const closed = layout.closed.filter((i) => ids.includes(i))
  const board = useRef<HTMLDivElement>(null)
  const badge = useRef<HTMLDivElement>(null)
  const drag = useRef<{ source: number; target: number; x: number; y: number; id: number } | undefined>(
    undefined,
  )
  const identity = JSON.stringify(ids)
  useLayoutEffect(() => {
    const root = board.current!
    // Measure the actual content width after scrollbar and sidebar changes.
    // Pixel rows also pack folded charts and variable-length formula captions.
    const observer = new ResizeObserver((entries) => {
      for (const { target, contentRect, borderBoxSize } of entries) {
        const el = target as HTMLElement
        if (el === root) {
          // A compact column needs 300px, plus the gap between columns.
          const gap = parseFloat(getComputedStyle(root).getPropertyValue('--compact-gap'))
          const count = Math.max(1, Math.floor((contentRect.width + gap) / (300 + gap)))
          // Small selections use the available width and up to two taller
          // rows. A custom span restores the full grid.
          const columns = balanced
            ? Math.min(count, ids.length === 4 ? 2 : Math.min(3, ids.length))
            : count
          root.classList.toggle('two-rows', balanced && ids.length <= 2 * columns)
          root.style.setProperty('--compact-columns', String(columns))
        } else {
          const height = borderBoxSize[0]?.blockSize ?? el.getBoundingClientRect().height
          el.style.gridRowEnd = 'span ' + Math.max(1, Math.ceil(height))
        }
      }
    })
    observer.observe(root)
    for (const el of root.querySelectorAll(':scope > .board-tile'))
      observer.observe(el, { box: 'border-box' })
    return () => observer.disconnect()
  }, [identity, balanced])
  function reveal(index: number) {
    requestAnimationFrame(() =>
      board.current?.querySelectorAll('.board-tile')[index]?.scrollIntoView({ block: 'nearest' }),
    )
  }
  function move(source: number, target: number) {
    if (source === target || target < 0 || target >= items.length) return
    const next = order.slice()
    next.splice(target, 0, ...next.splice(source, 1))
    // Retain hidden panel positions when the visible ones are reordered.
    let index = 0
    update({ ...layout, order: all.map((id) => (ids.includes(id) ? next[index++] : id)) })
    reveal(target)
  }
  function start(e: PointerEvent<HTMLButtonElement>, title: string, source: number) {
    if (e.button !== 0 || !e.isPrimary) return
    e.currentTarget.setPointerCapture(e.pointerId)
    badge.current!.textContent = title
    drag.current = { source, target: source, x: e.clientX, y: e.clientY, id: e.pointerId }
  }
  function over(e: PointerEvent) {
    const d = drag.current
    if (!d || d.id !== e.pointerId) return
    const chip = badge.current!
    if (!chip.classList.contains('visible') && Math.hypot(e.clientX - d.x, e.clientY - d.y) < 4) return
    chip.classList.add('visible')
    chip.style.transform = 'translate(' + (e.clientX + 10) + 'px,' + (e.clientY + 10) + 'px)'
    const dest = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>('.board-tile')
    if (dest && board.current?.contains(dest)) {
      d.target = Number(dest.dataset.index)
      board.current.querySelector('.drop-here')?.classList.remove('drop-here')
      dest.classList.add('drop-here')
    }
    const mobile = window.innerWidth <= 740
    const area = dashboard ? board.current! : board.current!.parentElement!
    const rect = area.getBoundingClientRect()
    const delta =
      e.clientY > (mobile ? innerHeight - 70 : rect.bottom - 36)
        ? 16
        : e.clientY < (mobile ? 65 : rect.top + 36)
          ? -16
          : 0
    if (delta) (mobile ? window : area).scrollBy(0, delta)
  }
  function end(e: PointerEvent) {
    const d = drag.current
    if (!d || d.id !== e.pointerId) return
    drag.current = undefined
    badge.current!.classList.remove('visible')
    board.current?.querySelector('.drop-here')?.classList.remove('drop-here')
    if (e.type === 'pointerup') move(d.source, d.target)
  }
  return (
    <div
      className={'board ' + (dashboard ? 'dashboard' : name)}
      ref={board}
      onPointerMove={over}
      onPointerUp={end}
      onPointerCancel={end}
      onLostPointerCapture={end}
    >
      {order.map((id, index) => {
        const hidden = closed.includes(id)
        const size = layout.sizes[id] ?? (name === 'metric-grid' && items.length === 1 ? solo : unit)
        return (
          <div
            className={'board-tile' + (hidden ? ' collapsed' : '')}
            key={id}
            data-index={index}
            data-panel={id}
            style={{ '--tile-cols': hidden ? 1 : size[0], '--tile-rows': size[1] } as CSSProperties}
          >
            <Tile.Provider
              value={{
                closed: hidden,
                size,
                resize: (next) => {
                  update({ ...layout, sizes: { ...layout.sizes, [id]: next } })
                  reveal(index)
                },
                toggle: () =>
                  update({
                    ...layout,
                    closed: hidden ? layout.closed.filter((k) => k !== id) : [...layout.closed, id],
                  }),
                move: (by) => move(index, index + by),
                start: (e, title) => start(e, title, index),
              }}
            >
              {items.find((i) => i.id === id)!.content}
            </Tile.Provider>
          </div>
        )
      })}
      <div className="board-tools">
        <span>{items.length > 1 && 'Drag a grip to move · '}Use the grid icon to resize</span>
        <div className="spacer" />
        {closed.length > 0 && (
          <button
            className="link"
            onClick={() =>
              update({ ...layout, closed: layout.closed.filter((id) => !ids.includes(id)) })
            }
          >
            Open all
          </button>
        )}
        <button className="link" onClick={() => update(empty)}>
          Reset layout
        </button>
      </div>
      <div ref={badge} className="drag-badge" />
    </div>
  )
}
