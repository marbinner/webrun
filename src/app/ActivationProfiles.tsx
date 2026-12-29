import { useMemo, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import { studiedActivations, profiles, type Profile, profile, signalTrace } from '../activationProfiles'
import { type Config, registry } from '../config'
import { mint, amber, Pick, Panel, Plot } from '../plots'

const short: Record<Profile, string> = {
  'Moment Balance': 'Balance',
  'Centered Huber': 'Huber',
  'Centered Dip': 'Centered Dip',
  'Gaussian Dip': 'Gaussian Dip',
}
const input = { label: 'x', value: (i: number) => (i - 200) / 50, ticks: [0, 100, 200, 300, 400] }
function trace(name: Profile, depth: number, signal: boolean, q: number) {
  if (signal) return signalTrace(name, depth, q)
  const f = profile(name, depth)
  return Array.from({ length: 401 }, (_, i) => f(input.value(i)))
}

export function useProfilePanels(c: Config, sweep?: () => void) {
  const active = studiedActivations.find((p) => p === c.activation)
  const [depth, setDepth] = useState(c.depth)
  const [comparison, compare] = useState<Profile>(
    c.activation === 'Centered Huber' ? 'Moment Balance' : 'Centered Huber',
  )
  const [mode, choose] = useState(c.activation === 'Moment Balance' ? 'Signal' : 'Shape')
  const [initial, setInitial] = useState(2)
  const [index, setIndex] = useState(250)
  const [layer, setLayer] = useState<number>()
  const [hover, onHover] = useState<number>()
  const signal = mode === 'Signal'
  const curves = useMemo(() => {
    if (!active || ['Custom', 'Linear', 'Deep linear'].includes(c.model)) return
    const first = trace(active, depth, signal, initial)
    const second = trace(comparison, depth, signal, initial)
    const pair = (key: 'value' | 'slope') => [
      { name: short[active], color: mint, ys: first.map((p) => p[key]) },
      { name: short[comparison], color: amber, dash: true, ys: second.map((p) => p[key]) },
    ]
    return { output: pair('value'), slope: pair('slope') }
  }, [active, c.model, comparison, depth, signal, initial])
  if (!curves || !active) return []
  const plot = {
    ...(signal
      ? {
          xAxis: {
            label: 'Layer',
            ticks: Array.from({ length: 5 }, (_, i) => Math.round((depth * i) / 4)),
            value: (i: number) => i,
          },
          t: Math.min(depth, layer ?? depth),
          steps: depth,
          select: setLayer,
        }
      : { xAxis: input, steps: 400, t: index, select: setIndex }),
    hover,
    onHover,
  }
  return [
    {
      id: 'profile',
      content: (
        <Panel
          title={active}
          info="Shape compares a single activation and its derivative. Signal models a plain network with zero biases and independent Gaussian weights of variance 1/fan-in. These controls affect the preview only."
          action={
            sweep && (
              <button className="link" onClick={sweep}>
                Preview sweep <ArrowRight />
              </button>
            )
          }
        >
          <div className="activation-preview profile-preview">
            <div className="choice" role="group" aria-label="Preview mode">
              {['Shape', 'Signal'].map((name) => (
                <button
                  key={name}
                  className={name === mode ? 'chosen' : ''}
                  aria-pressed={name === mode}
                  onClick={() => {
                    onHover(undefined)
                    choose(name)
                  }}
                >
                  {name}
                </button>
              ))}
            </div>
            <div>
              Compare with{' '}
              <Pick
                label="Comparison activation"
                value={comparison}
                options={profiles.filter((p) => p !== active)}
                set={(name) => compare(name as Profile)}
              />
            </div>
            <label>
              <span>
                Preview depth <b>{depth}</b>
              </span>
              <input
                aria-label="Preview depth"
                type="range"
                min={1}
                max={registry.depth.max}
                value={depth}
                onChange={(e) => {
                  setDepth(+e.target.value)
                  setLayer(undefined)
                }}
              />
            </label>
            {signal ? (
              <label>
                <span>
                  Initial mean square <b>{initial.toFixed(2)}</b>
                </span>
                <input
                  type="range"
                  aria-label="Initial mean square"
                  value={initial}
                  min={0.1}
                  max={4}
                  step={0.05}
                  onChange={(e) => setInitial(+e.target.value)}
                />
              </label>
            ) : (
              <label>
                <span>
                  Input <b>{input.value(index).toFixed(2)}</b>
                </span>
                <input
                  type="range"
                  aria-label="Preview input"
                  value={input.value(index)}
                  min={-4}
                  max={4}
                  step={0.02}
                  onChange={(e) => setIndex(200 + Math.round(+e.target.value * 50))}
                />
              </label>
            )}
            <div>
              <span>
                {signal ? 'Gaussian model' : 'Single activation'} · Run depth {c.depth}
              </span>
              {depth !== c.depth && (
                <button
                  className="link"
                  onClick={() => {
                    setDepth(c.depth)
                    setLayer(undefined)
                  }}
                >
                  Reset preview
                </button>
              )}
            </div>
          </div>
        </Panel>
      ),
    },
    {
      id: 'profile-output',
      content: (
        <Plot
          {...plot}
          title={signal ? 'Mean square' : 'Activation output'}
          info={
            signal
              ? 'Expected squared output at each layer under Gaussian mixing. Moment Balance pulls it toward one for any symmetric input. Training below uses actual data and weights.'
              : 'Activation value at input x. Hover or drag on either plot to inspect the same input.'
          }
          series={curves.output}
          fitY={signal}
        />
      ),
    },
    {
      id: 'profile-slope',
      content: (
        <Plot
          {...plot}
          title={signal ? 'Gradient gain' : 'Activation slope'}
          info={
            signal
              ? 'Cumulative product of the expected squared slopes under the ideal Gaussian model. A value near one suggests stable mean squared gradients at initialization. This is separate from the measured gradient norm below.'
              : 'The local derivative multiplies the incoming gradient. Centered Huber has constant slopes outside ±2.5. Moment Balance and the dips approach equal slopes in both tails.'
          }
          series={curves.slope}
          fitY={signal}
        />
      ),
    },
  ]
}
