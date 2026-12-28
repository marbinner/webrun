import { useState } from 'react'
import { Play } from 'lucide-react'
import { type Config, lrAt, registry, limits } from './config'
import { validate } from './graph'
import { type Run, runName } from './run'
import { Modal } from './ui'

export function ContinueTraining({
  run,
  close,
  go,
}: {
  run: Run
  close: () => void
  go: (c: Config) => void
}) {
  const c = run.c,
    t = run.states.at(-1)!.t
  const max = registry.steps.max - t
  const [amount, setAmount] = useState(String(Math.min(100, max)))
  const [rate, setRate] = useState(String(Math.max(registry.lr.min, lrAt(c, Math.max(0, t - 1)))))
  const next = {
    ...c,
    steps: t + Number(amount),
    lr: Number(rate),
    schedule: 'Constant',
    backend: run.path === 'WebGPU' ? 'WebGPU' : 'WASM',
  }
  let error = ''
  try {
    if (!Number.isInteger(+amount) || +amount <= 0 || +amount > max)
      throw Error('Enter 1–' + max + ' additional steps.')
    if (
      next.record === 'Full' &&
      validate({ ...next, record: 'Checkpoints' }).traceBytes > limits.fullHistory
    )
      next.record = 'Checkpoints'
    validate(next)
  } catch (e) {
    error = (e as Error).message
  }
  return (
    <Modal name={'Continue ' + runName(run.id)} close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (!error) go(next)
        }}
      >
        <div className="dialog-body">
          <p>
            Resume at step <b>{t}</b> on {run.path} with the saved weights, optimizer state and random
            streams. Earlier measurements stay in this run.
          </p>
          <div className="two">
            <label className="fieldbox">
              Additional steps
              <input
                type="number"
                autoFocus
                min={1}
                max={max}
                step={1}
                value={amount}
                onChange={(e) => setAmount(e.target.value)}
              />
            </label>
            <label className="fieldbox">
              Learning rate
              <input
                type="number"
                min={registry.lr.min}
                max={registry.lr.max}
                step="any"
                value={rate}
                onChange={(e) => setRate(e.target.value)}
              />
            </label>
          </div>
          {next.record !== c.record && (
            <p>Full recording would exceed 256 MB. Extra steps will use checkpoints.</p>
          )}
          {c.schedule !== 'Constant' && (
            <p>
              The {c.schedule.toLowerCase()} schedule {run.cancelled ? 'stopped' : 'ended'}. Extra steps
              use a constant rate, starting with the last applied rate or the minimum supported rate of
              10⁻⁸.
            </p>
          )}
          {error ? (
            <span className="error">{error}</span>
          ) : (
            <div className="continue-summary">
              {c.optimizer} · {c.precision}{' '}
              <b>
                Step {t} → {next.steps}
              </b>
            </div>
          )}
        </div>
        <div className="dialog-footer">
          <button type="button" onClick={close}>
            Cancel
          </button>
          <button className="primary" disabled={!!error}>
            <Play />
            Continue training
          </button>
        </div>
      </form>
    </Modal>
  )
}
