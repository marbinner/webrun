import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Config } from '../config'
import type { Surface } from '../engine'
import { imageSources } from '../images'
import { Panel } from '../plots'
import { useTile } from '../board'

function Example({ pixels, index, dataset }: { pixels: Uint8Array; index: number; dataset: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const { side, channels } = imageSources[dataset]
  useLayoutEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    const image = ctx.createImageData(side, side)
    for (let i = 0; i < side * side; i++) {
      const j = (index * side * side + i) * channels
      for (let k = 0; k < 3; k++) image.data[4 * i + k] = pixels[j + (k % channels)]
      image.data[i * 4 + 3] = 255
    }
    ctx.putImageData(image, 0, 0)
  }, [side, channels, index, pixels])
  return <canvas ref={ref} width={side} height={side} />
}

export function ImagePredictions({
  c,
  view,
  onVisibility,
}: {
  c: Config
  view?: Surface
  onVisibility: (show: boolean) => void
}) {
  const closed = useTile()?.closed
  useEffect(() => onVisibility(!closed), [closed, onVisibility])
  const [focus, set] = useState(0)
  const { labels } = imageSources[c.dataset]
  const predictions = labels.map((label, i) => {
    const scores = view?.surface.slice(10 * i, 10 * i + 10) ?? new Float32Array(0)
    const best = scores.indexOf(Math.max(...scores))
    const confidence = 1 / scores.reduce<number>((s, v) => s + Math.exp(v - scores[best]), 0)
    return {
      label,
      best,
      text:
        label +
        ' → ' +
        labels[best] +
        (c.loss === 'Cross-entropy' ? ' · ' + (confidence * 100).toFixed(1) + '%' : ''),
    }
  })
  return (
    <Panel
      title="Validation images"
      info="One held-out example per class, in label order. Images show original pixels. Green means correct, pink means incorrect. Select an image to see its label and the predicted class."
      action={<small className="subtle">{c.dataset}</small>}
    >
      {view?.pixels ? (
        <>
          <div className="image-grid">
            {predictions.map(({ label, best, text }, i) => (
              <button
                key={label}
                aria-label={text}
                title={text}
                aria-pressed={focus === i}
                className={i === best ? 'correct' : 'wrong'}
                onFocus={() => set(i)}
                onClick={() => set(i)}
                onPointerEnter={() => set(i)}
              >
                <Example pixels={view.pixels!} index={i} dataset={c.dataset} />
              </button>
            ))}
          </div>
          <div className="image-caption">
            <span>{predictions[focus].text}</span>
            <span>Step {view.t}</span>
          </div>
        </>
      ) : (
        <div className="loading">Loading {c.dataset}…</div>
      )}
    </Panel>
  )
}
