import { useState, type ReactNode } from 'react'
import {
  Activity,
  BookOpen,
  Braces,
  ChevronDown,
  Database,
  Settings2,
  Network,
  PanelLeftClose,
  RotateCcw,
  Undo2,
  X,
  SlidersHorizontal,
  GitFork,
} from 'lucide-react'
import {
  type Config,
  base,
  registry,
  type Field,
  datasets,
  synthetic,
  precisionInfo,
  withDataset,
} from './config'
import { imageNames, imageShape } from './images'
import { Mini } from './plots'
import { experiments, topics, type Experiment } from './experiments'
import { Modal, type Change, FieldBox } from './ui'

const presetGroups = topics.map((topic) => (
  <optgroup key={topic} label={topic}>
    {experiments
      .filter((e) => e.topic === topic)
      .map((e) => (
        <option key={e.title}>{e.title}</option>
      ))}
  </optgroup>
))

export function Controls({
  c,
  preset,
  runPreset,
  busy,
  browse,
  change,
  open,
  primary,
  dirty,
  hide,
  close,
  revert,
}: {
  c: Config
  preset?: Experiment
  runPreset: (config: Config) => void
  busy: boolean
  browse: () => void
  change: Change
  open: (m: string) => void
  primary: ReactNode
  dirty: boolean
  hide: () => void
  close: () => void
  revert: () => void
}) {
  const shape = imageShape(c)
  const f = (k: Field, title?: string) => <FieldBox k={k} c={c} change={change} title={title} />
  return (
    <aside className="sidebar experiment" aria-label="Experiment settings">
      <div className="config-title">
        <h2>Experiment</h2>
        <span className="spacer" />
        <button className="icon" title="Reset settings" onClick={() => change(base)}>
          <RotateCcw />
        </button>
        <button className="icon" title="Experiment JSON" onClick={() => open('json')}>
          <Braces />
        </button>
        <button className="icon hide-sidebar" title="Hide experiment pane" onClick={hide}>
          <PanelLeftClose />
        </button>
        <button className="icon close-sidebar" title="Close controls" onClick={close}>
          <X />
        </button>
      </div>
      <div className="preset-control">
        <label className="selectbox">
          <span>Preset</span>
          <select
            aria-label="Experiment preset"
            aria-description="Selecting a preset starts training immediately."
            disabled={busy}
            value={preset?.title ?? ''}
            title={
              busy
                ? 'Training in progress'
                : 'Select a preset to start training' +
                  (preset ? '\n' + preset.title + ' · ' + preset.question : '')
            }
            onChange={(event) => {
              const next = experiments.find((e) => e.title === event.target.value)
              if (next) runPreset(next.config)
            }}
          >
            <option disabled value="">
              Custom settings
            </option>
            {presetGroups}
          </select>
          <ChevronDown size={14} />
        </label>
        <button className="icon" title="Browse experiment presets" onClick={browse}>
          <BookOpen />
        </button>
      </div>
      <div className="config-scroll">
        <section>
          <div className="section-title">
            <Database />
            <label className="pick data-label">
              Dataset <ChevronDown />
              <select
                aria-label="Dataset"
                value={c.dataset}
                onChange={(e) => change(withDataset(c, e.target.value))}
              >
                {datasets.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
            </label>
            <span className="spacer" />
            <button className="link" onClick={() => open('Data')}>
              {c.size.toLocaleString()} samples
              <ChevronDown size={13} />
            </button>
          </div>
          <div className="datasets">
            {synthetic.map((name) => (
              <button
                key={name}
                aria-pressed={c.dataset === name}
                className={c.dataset === name ? 'chosen' : ''}
                onClick={() => change(withDataset(c, name))}
              >
                <Mini name={name} />
                {name}
              </button>
            ))}
          </div>
          <div className="image-choices">
            {imageNames.map((name) => (
              <button
                key={name}
                aria-pressed={name === c.dataset}
                onClick={() => change(withDataset(c, name))}
              >
                {name}
              </button>
            ))}
          </div>
          {shape && (
            <button className="link image-details" onClick={() => open('Data')}>
              {shape.side} × {shape.side} {shape.channels === 3 ? 'RGB' : 'gray'} · 10 classes ·{' '}
              {c.resolution} <ChevronDown />
            </button>
          )}
        </section>
        <section>
          <div className="section-title">
            <Network />
            Network
            <span className="spacer" />
            <button className="link" title="Open network settings" onClick={() => open('Graph builder')}>
              Builder <ChevronDown />
            </button>
          </div>
          {['Linear', 'Deep linear', 'Custom'].includes(c.model) ? (
            f('model', 'Model')
          ) : (
            <div className="two">
              {f('model', 'Model')}
              {f('activation')}
            </div>
          )}
          {c.model === 'Custom' ? (
            <button className="fullwidth" onClick={() => open('Graph builder')}>
              <Braces /> Edit graph
            </button>
          ) : (
            c.model !== 'Linear' && (
              <div className="two">
                {f('depth', c.model === 'RNN' ? 'RNN layers' : undefined)}
                {f('width', 'Layer width')}
              </div>
            )
          )}
        </section>
        <section>
          <div className="section-title">
            <Activity />
            Optimization
            <span className="spacer" />
            <button className="link" title="Objective and schedule" onClick={() => open('Learning')}>
              {c.loss} <ChevronDown />
            </button>
          </div>
          <div className="two">
            {f('optimizer')}
            {f('lr')}
          </div>
          <div className="two">
            {f('batch')}
            {f('steps')}
          </div>
        </section>
        <section>
          <div className="section-title">
            <SlidersHorizontal />
            Runtime
            <span className="spacer" />
            <button
              className="link"
              title="Recording and Hessian probes"
              onClick={() => open('Recording')}
            >
              Recording <ChevronDown />
            </button>
          </div>
          <div className={'two ' + (c.precision.length > 9 ? 'wide-precision' : '')}>
            {f('precision')}
            {f('seed')}
          </div>
          {c.precision !== 'FP32' && (
            <button className="profile-info" onClick={() => open('Precision')}>
              {precisionInfo(c.precision)}
            </button>
          )}
          <button className="advanced" onClick={() => open('settings')}>
            <Settings2 />
            Advanced settings
          </button>
        </section>
      </div>
      <div className="sidebar-foot">
        {dirty && (
          <div className="draft-note">
            <span>
              <i className="dirty" />
              Draft settings
            </span>
            <button className="link" title="Restore the current run’s settings" onClick={revert}>
              <Undo2 />
              Revert
            </button>
          </div>
        )}
        {primary}
      </div>
    </aside>
  )
}
export function Fork({
  c,
  t,
  close,
  go,
}: {
  c: Config
  t: number
  close: () => void
  go: (x: Config) => void
}) {
  const [cfg, set] = useState({
    ...c,
    steps: Math.max(c.steps, Math.min(registry.steps.max, t + 100)),
    lr: c.lr / 2,
  })
  return (
    <Modal name={'Fork at step ' + t} close={close}>
      <div className="dialog-body">
        <p>
          Branch from this state with the same weights, optimizer history and random stream. Compare the
          result against the original run.
        </p>
        <div className="two">
          <FieldBox k="lr" c={cfg} change={set} />
          <FieldBox k="steps" c={cfg} title="End step" change={set} />
        </div>
      </div>
      <div className="dialog-footer">
        <button className="primary" disabled={cfg.steps <= t} onClick={() => go(cfg)}>
          <GitFork />
          Fork & train
        </button>
      </div>
    </Modal>
  )
}
