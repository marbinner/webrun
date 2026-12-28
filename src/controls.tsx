import { useState, type ReactNode } from 'react'
import {
  Activity,
  BookOpen,
  Braces,
  ChevronDown,
  Database,
  Settings2,
  Network,
  RotateCcw,
  SlidersHorizontal,
  GitFork,
} from 'lucide-react'
import { type Config, base, registry, type Field, datasets, precisionInfo } from './config'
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
  browse,
  change,
  open,
  primary,
  dirty,
}: {
  c: Config
  preset?: Experiment
  browse: () => void
  change: Change
  open: (m: string) => void
  primary: ReactNode
  dirty: boolean
}) {
  const f = (k: Field, title?: string) => <FieldBox k={k} c={c} change={change} title={title} />
  return (
    <aside className="sidebar">
      <div className="config-title">
        <h2>Experiment</h2>
        {dirty && <i className="dirty" title="Settings changed" />}
        <span className="spacer" />
        <button className="icon" title="Reset settings" onClick={() => change(base)}>
          <RotateCcw />
        </button>
        <button className="icon" title="Experiment JSON" onClick={() => open('json')}>
          <Braces />
        </button>
      </div>
      <div className="preset-control">
        <label className="selectbox">
          <span>Preset</span>
          <select
            aria-label="Experiment preset"
            value={preset?.title ?? ''}
            title={preset && preset.title + ' · ' + preset.question}
            onChange={(event) => {
              const next = experiments.find((e) => e.title === event.target.value)
              if (next) change(next.config)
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
            Dataset
            <span className="spacer" />
            <button className="link" onClick={() => open('Data')}>
              {c.size.toLocaleString()} samples
              <ChevronDown size={13} />
            </button>
          </div>
          <div className="datasets">
            {datasets.slice(0, 3).map((name) => (
              <button
                key={name}
                className={c.dataset === name ? 'chosen' : ''}
                onClick={() => change({ ...c, dataset: name })}
              >
                <Mini name={name} />
                {name}
              </button>
            ))}
          </div>
          {datasets.indexOf(c.dataset) > 2 && f('dataset')}
        </section>
        <section>
          <div className="section-title">
            <Network />
            Network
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
                {f('depth')}
                {f('width', 'Layer width')}
              </div>
            )
          )}
        </section>
        <section>
          <div className="section-title">
            <Activity />
            Optimization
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
      <div className="sidebar-foot">{primary}</div>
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
