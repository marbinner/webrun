import { useEffect, useEffectEvent } from 'react'
import { Modal } from '../ui'
import { tabs } from './Header'

type Actions = Record<string, (() => void) | false | undefined>
const repeatable = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown'])

// Scope each key to the component that owns the action. Read the current step
// and enabled state without reinstalling listeners on every training frame.
export function useKeys(actions: Actions, enabled = true) {
  const handle = useEffectEvent((e: KeyboardEvent) => {
    if (
      !enabled ||
      e.defaultPrevented ||
      e.isComposing ||
      e.altKey ||
      !(e.target instanceof HTMLElement)
    )
      return
    const el = e.target
    if (
      document.querySelector('dialog[open], .popover') ||
      ('showPopover' in HTMLElement.prototype && document.querySelector('.size-picker:popover-open'))
    )
      return
    const modified = e.metaKey || e.ctrlKey
    if (modified && (e.key !== 'Enter' || e.shiftKey)) return
    if (e.key === 'Escape' && el.matches('input,select,textarea')) {
      el.blur()
      return
    }
    if (el.isContentEditable || el.closest('textarea,[role="textbox"]')) return
    if (el.matches('select,input') && !el.matches('.timeline input[type="range"]') && !modified) return
    if (e.key === ' ' && el.closest('button,summary,a') && el.matches(':focus-visible')) return
    const key = modified
      ? 'Mod+Enter'
      : e.shiftKey && e.key.startsWith('Arrow')
        ? 'Shift+' + e.key
        : e.key.length === 1
          ? e.key.toLowerCase()
          : e.key
    if (!Object.hasOwn(actions, key) || !actions[key]) return
    e.preventDefault()
    if (!e.repeat || repeatable.has(e.key)) actions[key]()
  })
  useEffect(() => {
    window.addEventListener('keydown', handle)
    return () => window.removeEventListener('keydown', handle)
  }, [])
}

const mod = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'
const groups = [
  [
    'Timeline',
    [
      ['One step', '← →'],
      ['Ten steps', 'Shift + ← →'],
      ['100 steps', 'PgUp PgDn'],
      ['First / latest', 'Home End'],
      ['Go to step', 'G'],
      ['Play / pause', 'Space'],
      ['Reverse / pause / forward', 'J K L'],
      ['Slower / faster', '− +'],
      ['Previous / next tensor in Graph', '↑ ↓'],
    ],
  ],
  [
    'Workspace',
    [
      ['Run or pause training', mod + ' + Enter'],
      ['Experiment presets', 'P'],
      ['Run setup', 'S'],
      ['Switch runs', 'R'],
      ['Compare / clear comparison', 'C'],
      ['Fork at this step', 'F'],
      ['Train more', 'T'],
      ['Keyboard shortcuts', '?'],
      ['Close / leave a field', 'Esc'],
    ],
  ],
] as const

export function Shortcuts({ close }: { close: () => void }) {
  return (
    <Modal name="Keyboard shortcuts" wide close={close}>
      <div className="dialog-body shortcuts">
        <div className="shortcut-tabs">
          {tabs.map(([name], i) => (
            <span key={name}>
              <kbd>{i + 1}</kbd>
              {name}
            </span>
          ))}
        </div>
        <div className="shortcut-columns">
          {groups.map(([title, rows]) => (
            <section key={title}>
              <h3>{title}</h3>
              {rows.map(([action, keys]) => (
                <div key={action}>
                  <span>{action}</span>
                  {keys
                    .split(' ')
                    .map((key, i) =>
                      key === '+' && i === 1 && keys.length > 3 ? (
                        <small key={i}>+</small>
                      ) : (
                        <kbd key={i}>{key}</kbd>
                      ),
                    )}
                </div>
              ))}
            </section>
          ))}
        </div>
        <p>
          Hold an arrow to keep stepping. Moving to a step pauses replay. Press Esc to leave a field
          before using shortcuts.
        </p>
      </div>
    </Modal>
  )
}
