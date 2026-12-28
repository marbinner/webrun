import { imageShape } from './images'
import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, Eye, Grid2x2, Play, Search } from 'lucide-react'
import { names } from './app/RunList'
import { type Config, type Field, registry } from './config'
import { data } from './data'
import { experiments, topics, type Experiment } from './experiments'
import { mint, purple } from './plots'
import { Modal } from './ui'

const searchable = experiments.map((e) => ({
  experiment: e,
  text: [
    e.title,
    e.topic,
    e.question,
    e.watch,
    e.config.model,
    names[e.config.dataset],
    e.config.dataset,
    e.config.activation,
    e.config.precision,
    e.config.optimizer,
    e.score,
    e.config.loss,
    e.config.init,
    ...Object.values(e.axes).flat(),
  ]
    .join(' ')
    .toLowerCase(),
}))

function TrainingPoints({ c }: { c: Config }) {
  return (
    <svg
      className="preset-points"
      viewBox="-2.3 -2.3 4.6 4.6"
      role="img"
      aria-label={names[c.dataset] + ' training samples'}
    >
      {data(c).map(([x, y, v], i) => (
        <circle key={i} cx={x} cy={-y} r={0.065} fill={v ? mint : purple} opacity={0.87} />
      ))}
    </svg>
  )
}

type Actions = {
  busy: boolean
  load: (config: Config) => void
  run: (config: Config) => void
  sweep: (e: Experiment) => void
}

function Preview({
  experiment: e,
  busy,
  load,
  run,
  sweep,
  back,
}: Actions & { experiment: Experiment; back: () => void }) {
  const c = e.config
  const shape = imageShape(c)
  const count = Object.values(e.axes).reduce((n, axis) => n * axis.length, 1)
  return (
    <div className="preset-preview">
      <div className="preset-description">
        <button className="link preset-back" onClick={back}>
          <ArrowLeft /> All presets
        </button>
        <div className="preset-intro">
          <div>
            <small>{e.topic}</small>
            <h2>{e.title}</h2>
            <p>{e.question}</p>
          </div>
          {!shape && <TrainingPoints c={c} />}
        </div>
        <dl className="preset-config">
          <dt>Data</dt>
          <dd>
            {names[c.dataset]} · {c.size} samples ·{' '}
            {shape
              ? shape.side + ' × ' + shape.side + ' × ' + shape.channels + ' · 10 classes'
              : 'noise ' + c.noise}
          </dd>
          <dt>Network</dt>
          <dd>
            {c.model === 'Custom' || c.model === 'Linear'
              ? c.model
              : [
                  c.model,
                  c.depth + ' × ' + c.width,
                  ...(c.model === 'Deep linear' ? [] : [c.activation]),
                ].join(' · ')}{' '}
            · {c.loss}
          </dd>
          <dt>Initialization</dt>
          <dd>
            {c.init} · scale {c.scale}
          </dd>
          <dt>Optimizer</dt>
          <dd>
            {c.optimizer} · η {c.lr}
            {c.optimizer === 'SGD' && ' · momentum ' + c.momentum}
            {c.decay > 0 && ' · decay ' + c.decay}
            {c.schedule !== 'Constant' && ' · ' + c.schedule}
          </dd>
          <dt>Training</dt>
          <dd>
            {c.steps} steps · batch {c.batch} · seed {c.seed}
          </dd>
          <dt>Precision</dt>
          <dd>
            {c.precision}
            {c.gradFormat !== 'FP32' && ' · ' + c.gradFormat + ' adjoints'} · {c.backend}
          </dd>
          <dt>Hessian</dt>
          <dd>
            {c.probe ? 'Every ' + c.probe + ' steps · ' + (c.probeSize || c.size) + ' samples' : 'Off'}
          </dd>
        </dl>
        {c.model === 'Custom' && <pre>{c.graph}</pre>}
        <h3>What to watch</h3>
        <p>{e.watch}</p>
        {c.timing === 'Monitor' && (
          <p>
            After an alarm, open <b>Timing lab</b> and choose{' '}
            <b>{e.lab === 'Cancellation' ? 'Test controls' : 'Test shifts'}</b>.
          </p>
        )}
        <div className="preset-sweep">
          <h3>
            <Grid2x2 /> Matched sweep <small>{count} trials</small>
            <button className="link" disabled={busy} onClick={() => sweep(e)}>
              Preview sweep <ArrowRight />
            </button>
          </h3>
          <dl>
            {Object.entries(e.axes).map(([k, values]) => (
              <div key={k}>
                <dt>{registry[k as Field].title}</dt>
                <dd>{values.join(' · ')}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
      <div className="dialog-footer">
        {busy && <span className="dim">Training in progress</span>}
        <button onClick={() => load(c)}>Load settings</button>
        <button className="primary" onClick={() => run(c)} disabled={busy}>
          <Play /> Run preset
        </button>
      </div>
    </div>
  )
}

export default function ExperimentLibrary({
  initial,
  close,
  ...actions
}: Actions & {
  initial?: Experiment
  close: () => void
}) {
  const [query, search] = useState('')
  const [choice, choose] = useState(initial)
  const [topicFilter, setTopic] = useState('')
  const [detail, showDetail] = useState(false)
  const terms = query.trim().toLowerCase().split(/\s+/)
  const matches = searchable
    .filter(
      (item) =>
        (!topicFilter || topicFilter === item.experiment.topic) &&
        terms.every((word) => item.text.includes(word)),
    )
    .map((item) => item.experiment)
  // Prefer a title match over words scattered through the guide or dataset name.
  const selected =
    choice ??
    matches.find((e) => terms.every((word) => e.title.toLowerCase().includes(word))) ??
    matches[0]
  function filter(value: string) {
    search(value)
    choose(undefined)
  }
  const list = useRef<HTMLDivElement>(null)
  useEffect(() => {
    list.current?.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest' })
  }, [selected, detail])
  return (
    <Modal name="Experiment presets" wide close={close}>
      <div className={'preset-library' + (selected && detail ? ' viewing' : '')}>
        <div className="preset-index">
          <label className="preset-search">
            <Search />
            <input
              type="search"
              aria-label="Search presets"
              placeholder="Search presets"
              value={query}
              onChange={(e) => filter(e.target.value)}
            />
          </label>
          <select
            className="preset-topic"
            aria-label="Preset topic"
            value={topicFilter}
            onChange={(e) => {
              setTopic(e.target.value)
              filter('')
            }}
          >
            <option value="">All topics</option>
            {topics.map((topic) => (
              <option key={topic}>{topic}</option>
            ))}
          </select>
          <div className="preset-key">
            <Play /> {actions.busy ? 'Training in progress' : 'Select to run'}
            <span className="spacer" />
            <Eye /> Preview
          </div>
          <div className="preset-list" ref={list}>
            {!matches.length && (
              <p>
                No presets match.{' '}
                <button className="link" onClick={() => filter('')}>
                  Clear search
                </button>
              </p>
            )}
            {topics.map((topic) => {
              const group = matches.filter((e) => e.topic === topic)
              return (
                group.length > 0 && (
                  <div key={topic}>
                    <h3>{topic}</h3>
                    {group.map((e) => (
                      <div className="preset-row" key={e.title}>
                        <button
                          title={'Run ' + e.title}
                          disabled={actions.busy}
                          onClick={() => actions.run(e.config)}
                        >
                          {e.title}
                        </button>
                        <button
                          title={'Preview ' + e.title}
                          aria-pressed={e === selected}
                          onClick={() => {
                            choose(e)
                            showDetail(true)
                          }}
                        >
                          <Eye />
                        </button>
                      </div>
                    ))}
                  </div>
                )
              )
            })}
          </div>
        </div>
        {selected && (
          <Preview
            key={selected.title}
            {...actions}
            experiment={selected}
            back={() => showDetail(false)}
          />
        )}
      </div>
    </Modal>
  )
}
