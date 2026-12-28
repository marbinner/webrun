import { useMemo, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import { band, memoryTrace } from '../band'
import type { Config } from '../config'
import { amber, mint, Panel, Plot } from '../plots'

const time = { label: 't', ticks: [0, 25, 50, 75, 100], value: (i: number) => i }
const input = { label: 'x', ticks: [0, 100, 200, 300, 400], value: (i: number) => (i - 200) / 100 }
const shape = Array.from({ length: 401 }, (_, i) => {
  const x = input.value(i)
  const value = Math.tanh(x)
  return { band: band(x), tanh: { value, slope: 1 - value * value } }
})

export function useBandPanels(c: Config, sweep?: () => void) {
  const [mode, setMode] = useState(c.model === 'RNN' ? 'Memory' : 'Shape')
  const memory = mode === 'Memory'
  const [index, setIndex] = useState(250)
  const [step, setStep] = useState(100)
  const [hover, onHover] = useState<number>()
  const initial = input.value(index)
  const active = c.activation === 'Band 0.75' && !['Custom', 'Linear', 'Deep linear'].includes(c.model)
  const curves = useMemo(() => {
    if (!active) return
    const points = memory ? memoryTrace(initial, 100) : shape
    const series = (key: 'value' | 'slope') => [
      { name: 'Band', color: mint, ys: points.map((p) => p.band[key]) },
      { name: 'Tanh', color: amber, dash: true, ys: points.map((p) => p.tanh[key]) },
    ]
    return { values: series('value'), slopes: series('slope') }
  }, [active, memory, initial])
  if (!curves) return []
  const plot = {
    ...(memory
      ? { xAxis: time, steps: 100, t: step, select: setStep }
      : { xAxis: input, steps: 400, t: index, select: setIndex }),
    hover,
    onHover,
  }
  const label = memory ? 'Initial state' : 'Input'
  return [
    {
      id: 'band',
      content: (
        <Panel
          title="Band 0.75"
          info="Band is exactly linear from −0.75 to 0.75. Outside, the output approaches ±1. Memory feeds a single value back through the activation 100 times. This example is independent of the trained weights."
          action={
            sweep && (
              <button className="link" onClick={sweep}>
                Preview sweep <ArrowRight />
              </button>
            )
          }
        >
          <div className="activation-preview band-preview">
            <div className="choice" role="group" aria-label="Band preview">
              {['Shape', 'Memory'].map((name) => (
                <button
                  key={name}
                  aria-pressed={name === mode}
                  className={name === mode ? 'chosen' : ''}
                  onClick={() => setMode(name)}
                >
                  {name}
                </button>
              ))}
            </div>
            <div className="activation-formula">
              {memory ? 'hₜ = f(hₜ₋₁)' : 'f(x) = c + r / √(1 + 16r²)'}
            </div>
            <div>
              {memory
                ? 'Scalar example · unit weight, no input or bias'
                : 'c = clip(x, −0.75, 0.75) · r = x − c'}
            </div>
            <label>
              <span>
                {label} <b>{initial.toFixed(2)}</b>
              </span>
              <input
                type="range"
                aria-label={label}
                aria-valuetext={initial.toFixed(2)}
                min={-2}
                max={2}
                step={0.01}
                value={initial}
                onChange={(e) => setIndex(Math.round(+e.target.value * 100) + 200)}
              />
            </label>
          </div>
        </Panel>
      ),
    },
    {
      id: 'band-output',
      content: (
        <Plot
          {...plot}
          title={memory ? 'Stored value' : 'Activation output'}
          info={
            memory
              ? 'Each step applies the activation once more. A value inside the linear interval survives unchanged. Hover or drag to compare the two curves at the same step.'
              : 'Output f(x) for a single input. Drag on either plot to change the selected input.'
          }
          series={curves.values}
        />
      ),
    },
    {
      id: 'band-slope',
      content: (
        <Plot
          {...plot}
          title={memory ? 'State sensitivity' : 'Activation slope'}
          info={
            memory
              ? 'The derivative of the current state with respect to its initial value. A sensitivity of 1 preserves the gradient. The trained network also has input and recurrent weights.'
              : 'The slope multiplies the incoming gradient. Band has slope 1 throughout the linear interval. Outside it the slope falls as (1 + 16r²)⁻³ᐟ².'
          }
          series={curves.slopes}
        />
      ),
    },
  ]
}
