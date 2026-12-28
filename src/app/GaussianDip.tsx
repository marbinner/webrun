import { useMemo, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import { type Config, registry } from '../config'
import { type Dip, fixedDip, gaussianDip } from '../gaussianDip'
import { amber, mint, Panel, Plot } from '../plots'

const steps = 300
const xAxis = {
  label: 'x',
  value: (i: number) => (6 * i) / steps - 3,
  ticks: Array.from({ length: 7 }, (_, i) => (i * steps) / 6),
}
const inputs = Array.from({ length: steps + 1 }, (_, i) => xAxis.value(i))
const output = ({ a, b, c }: Dip, x: number) => a * x + c - b * Math.exp(-0.5 * x * x)
const slope = ({ a, b }: Dip, x: number) => a + x * (b * Math.exp(-0.5 * x * x))

// The two curves share a cursor in preactivation space, independent of training time.
export function useDipPanels(c: Config, sweep?: () => void) {
  const [preview, setPreview] = useState(c.depth)
  const [index, select] = useState(steps / 2)
  const [hover, onHover] = useState<number>()
  const curves = useMemo(() => {
    if (
      !['Gaussian Dip', 'Fixed Dip'].includes(c.activation) ||
      ['Custom', 'Linear', 'Deep linear'].includes(c.model)
    )
      return
    const dip = gaussianDip(preview)
    const series = (f: typeof output) => [
      { name: 'Scaled', color: mint, ys: inputs.map((x) => f(dip, x)) },
      { name: 'Fixed', color: amber, dash: true, ys: inputs.map((x) => f(fixedDip, x)) },
    ]
    return { dip, values: series(output), slopes: series(slope) }
  }, [c, preview])
  if (!curves) return []
  const { dip, values, slopes } = curves
  const plot = { xAxis, steps, t: index, select, hover, onHover }
  return [
    {
      id: 'dip',
      content: (
        <Panel
          title="Gaussian Dip"
          info="The scaled dip uses the same coefficients in every hidden layer. Through six layers it matches the fixed dip (α = ¼). Move the slider to preview both curves without changing the trained network."
          action={
            sweep && (
              <button className="link" onClick={sweep}>
                Preview sweep <ArrowRight />
              </button>
            )
          }
        >
          <div className="activation-preview">
            <div className="activation-formula">
              φ(x) ≈ {dip.a.toFixed(3)}x + {dip.c.toFixed(3)} − {dip.b.toFixed(3)}e<sup>−x²/2</sup>
            </div>
            <div className="dip-stats">
              <span>
                Scaled α <b>{dip.alpha.toFixed(6)}</b>
              </span>
              <span>
                Slope{' '}
                <b>
                  {slope(dip, -1).toFixed(3)} – {slope(dip, 1).toFixed(3)}
                </b>
              </span>
            </div>
            <label>
              <span>
                Preview depth <b>{preview}</b>
              </span>
              <input
                type="range"
                aria-label="Preview depth"
                min={registry.depth.min}
                max={registry.depth.max}
                value={preview}
                onChange={(e) => setPreview(+e.target.value)}
              />
            </label>
            <div>
              Run · {c.activation === 'Fixed Dip' ? 'fixed' : 'scaled'} · {c.depth} hidden{' '}
              {c.depth === 1 ? 'layer' : 'layers'}
              {c.depth !== preview && (
                <button className="link" onClick={() => setPreview(c.depth)}>
                  Reset preview
                </button>
              )}
            </div>
          </div>
        </Panel>
      ),
    },
    {
      id: 'dip-output',
      content: (
        <Plot
          {...plot}
          title="Activation output"
          info="Output φ(x) for preactivation x. The Gaussian term lowers the output most near zero. Hover or drag to read both charts."
          series={values}
        />
      ),
    },
    {
      id: 'dip-slope',
      content: (
        <Plot
          {...plot}
          title="Activation slope"
          info="The derivative φ′(x) multiplies the incoming gradient. It reaches its minimum at −1 and maximum at +1. Both approach 1 as depth increases."
          series={slopes}
        />
      ),
    },
  ]
}
