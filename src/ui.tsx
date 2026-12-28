import { useState, useEffect, useRef, type ReactNode } from 'react'
import { ChevronDown, Play, Pause, Square, X } from 'lucide-react'
import { type Config, registry, type Field, withDataset, synthetic } from './config'

export function Modal({
  name,
  close,
  children,
  wide = false,
}: {
  name: string
  close: () => void
  children: ReactNode
  wide?: boolean
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = dialog.current!
    el.showModal()
    return () => el.close()
  }, [])
  return (
    <dialog
      className={wide ? 'wide' : ''}
      ref={dialog}
      onCancel={close}
      aria-label={name}
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <div className="dialog-inner">
        <div className="dialog-head">
          <h2>{name}</h2>
          <button className="icon" title="Close" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  )
}
export type Change = (c: Config) => void
export function FieldBox({
  c,
  change,
  k,
  title,
}: {
  c: Config
  change: Change
  k: Field
  title?: string
}) {
  const r = registry[k],
    label = title ?? r.title
  const update = (v: string | number) => {
    if (k === 'dataset') return change(withDataset(c, String(v)))
    const next = { ...c, [k]: v }
    if (k === 'optimizer') {
      next.momentum = v === 'SGD' ? 0 : 0.9
      next.lr = v === 'SGD' ? 0.1 : 0.01
    }
    if (k === 'size') {
      next.batch = Math.min(next.batch, next.size)
      next.probeSize = Math.min(next.probeSize, next.size)
    }
    if (k === 'precision' && v === 'FP64') {
      next.actFormat = 'FP32'
      next.gradFormat = 'FP32'
    }
    change(next)
  }
  return (
    <label className="fieldbox">
      <span>{label}</span>
      {'options' in r ? (
        <div className="selectbox">
          <select value={c[k]} aria-label={label} onChange={(e) => update(e.target.value)}>
            {r.options
              .filter((v) => v !== 'Half-squared' || !synthetic.includes(c.dataset))
              .map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
          </select>
          <ChevronDown size={14} />
        </div>
      ) : (
        <Numeric
          value={+c[k]}
          min={r.min}
          max={r.max}
          step={'int' in r ? 1 : 'any'}
          label={label}
          set={update}
        />
      )}
    </label>
  )
}
export function Numeric({
  value,
  min,
  max,
  step,
  label,
  set,
}: {
  value: number
  min: number
  max: number
  step: number | string
  label: string
  set: (v: number) => void
}) {
  const [s, edit] = useState(String(value))
  useEffect(() => {
    if (+s !== value) edit(String(value))
  }, [value])
  return (
    <input
      aria-label={label}
      type="number"
      value={s}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        edit(e.target.value)
        if (e.target.value !== '') set(+e.target.value)
      }}
      onBlur={() => edit(String(value))}
    />
  )
}

export function Primary({
  busy,
  paused,
  start,
  pause,
  cancel,
  label,
  disabled = false,
}: {
  busy: boolean
  paused: boolean
  start: () => void
  pause: () => void
  cancel: () => void
  label: string
  disabled?: boolean
}) {
  return (
    <div className="primary-group">
      {busy ? (
        <>
          <button className="primary" onClick={pause}>
            {paused ? <Play /> : <Pause />}
            {paused ? 'Resume' : 'Pause'}
          </button>
          <button className="stop" title="Stop" onClick={cancel}>
            <Square fill="currentColor" />
          </button>
        </>
      ) : (
        <button className="primary" onClick={start} disabled={disabled}>
          <Play size={16} fill="currentColor" />
          {label}
          <kbd>{/Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'} ↵</kbd>
        </button>
      )}
    </div>
  )
}
