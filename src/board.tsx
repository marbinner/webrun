import {
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type PointerEvent,
} from 'react'
import { ChevronDown, ChevronRight, GripVertical } from 'lucide-react'

type Layout = { order: string[]; closed: string[] }
type Item = { id: string; content: ReactNode }
const Tile = createContext<{
  closed: boolean
  toggle: () => void
  move: (offset: number) => void
  start: (e: PointerEvent<HTMLButtonElement>, title: string) => void
} | null>(null)
export const useTile = () => useContext(Tile)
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
const empty: Layout = { order: [], closed: [] }
export function Board({ items, name }: { items: Item[]; name: string }) {
  const key = 'webrun-layout-' + name
  const [layout, save] = useState<Layout>(() => {
    try {
      const value = JSON.parse(localStorage.getItem(key) ?? 'null')
      if (Array.isArray(value?.order) && Array.isArray(value?.closed)) return value
    } catch {}
    return empty
  })
  const ids = items.map((i) => i.id)
  const order = Array.from(new Set([...layout.order.filter((i) => ids.includes(i)), ...ids]))
  const closed = layout.closed.filter((i) => ids.includes(i))
  function update(l: Layout) {
    save(l)
    try {
      localStorage.setItem(key, JSON.stringify(l))
    } catch {}
  }
  const board = useRef<HTMLDivElement>(null)
  const badge = useRef<HTMLDivElement>(null)
  const drag = useRef<{ source: number; target: number; x: number; y: number; id: number } | undefined>(
    undefined,
  )
  const identity = JSON.stringify(ids)
  useLayoutEffect(() => {
    // Compact rows close the space under each collapsed panel without splitting
    // the DOM order into columns. The same reading order works on narrow screens.
    const observer = new ResizeObserver((entries) => {
      for (const { target } of entries) {
        const el = target as HTMLElement
        el.style.gridRowEnd = 'span ' + Math.max(1, Math.ceil(el.getBoundingClientRect().height))
      }
    })
    for (const el of board.current!.querySelectorAll(':scope > .board-tile')) observer.observe(el)
    return () => observer.disconnect()
  }, [identity])
  function move(source: number, target: number) {
    if (source === target || target < 0 || target >= items.length) return
    const next = order.slice()
    next.splice(target, 0, ...next.splice(source, 1))
    update({ order: next, closed })
    requestAnimationFrame(() =>
      board.current?.querySelectorAll('.board-tile')[target]?.scrollIntoView({ block: 'nearest' }),
    )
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
    const area = name === 'dashboard' ? board.current! : board.current!.parentElement!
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
      className={'board ' + name}
      ref={board}
      onPointerMove={over}
      onPointerUp={end}
      onPointerCancel={end}
      onLostPointerCapture={end}
    >
      {order.map((id, index) => {
        const hidden = closed.includes(id)
        return (
          <div
            className={'board-tile' + (hidden ? ' collapsed' : '')}
            key={id}
            data-index={index}
            data-panel={id}
          >
            <Tile.Provider
              value={{
                closed: hidden,
                toggle: () =>
                  update({ order, closed: hidden ? closed.filter((k) => k !== id) : [...closed, id] }),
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
        <span>Drag a grip or focus it and use arrow keys</span>
        <div className="spacer" />
        {closed.length > 0 && (
          <button className="link" onClick={() => update({ order, closed: [] })}>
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
