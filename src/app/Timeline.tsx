import { useState, useEffect, useEffectEvent } from 'react'
import { ChevronLeft, ChevronRight, Pause, Play, SkipBack, SkipForward } from 'lucide-react'
import { Pick } from '../plots'
import { useKeys } from './shortcuts'

const speeds = ['0.25×', '0.5×', '1×', '2×', '4×']

export function Timeline({
  t,
  max,
  select,
  playing,
  advance,
  play,
  enabled,
}: {
  t: number
  max: number
  select: (i: number) => void
  advance: (i: number) => void
  playing: false | 1 | -1
  play: (direction: false | 1 | -1) => void
  enabled: boolean
}) {
  const [speed, setSpeed] = useState('1×')
  const [jump, setJump] = useState<string>()
  function finishJump() {
    if (jump && Number.isFinite(+jump)) select(Math.max(0, Math.min(max, Math.trunc(+jump))))
    setJump(undefined)
  }
  function start(direction: 1 | -1) {
    if (!max) return
    if (direction === 1 && t === max) advance(0)
    if (direction === -1 && t === 0) advance(max)
    play(direction)
  }
  const toggle = () => (playing ? play(false) : start(1))
  const beginJump = () => {
    play(false)
    setJump(String(t))
  }
  const changeSpeed = (by: number) =>
    setSpeed(speeds[Math.max(0, Math.min(speeds.length - 1, speeds.indexOf(speed) + by))])
  useKeys(
    {
      ArrowLeft: () => select(t - 1),
      ArrowRight: () => select(t + 1),
      'Shift+ArrowLeft': () => select(t - 10),
      'Shift+ArrowRight': () => select(t + 10),
      PageUp: () => select(t - 100),
      PageDown: () => select(t + 100),
      Home: () => select(0),
      End: () => select(max),
      g: beginJump,
      ' ': toggle,
      j: () => start(-1),
      k: () => play(false),
      l: () => start(1),
      '-': () => changeSpeed(-1),
      '=': () => changeSpeed(1),
      '+': () => changeSpeed(1),
    },
    enabled && jump === undefined,
  )
  const tick = useEffectEvent(() => {
    if (!playing) return
    const next = t + playing * Math.max(1, Math.ceil(max / 300))
    if (next <= 0 || next >= max) select(next)
    else advance(next)
  })
  useEffect(() => {
    if (!playing) return
    const timer = setInterval(tick, 60 / parseFloat(speed))
    return () => clearInterval(timer)
  }, [playing, speed])
  const label = playing ? 'Pause replay' : 'Play trajectory'
  return (
    <div className="timeline">
      <button
        className="icon"
        title="First step (Home)"
        aria-label="First step"
        aria-keyshortcuts="Home"
        onClick={() => select(0)}
      >
        <SkipBack />
      </button>
      <button
        className="icon"
        title="Previous step (←) · Shift for 10"
        aria-label="Previous step"
        aria-keyshortcuts="ArrowLeft Shift+ArrowLeft"
        onClick={() => select(t - 1)}
      >
        <ChevronLeft />
      </button>
      <button
        title={label + ' (Space) · J reverse, K pause, L forward'}
        aria-label={label}
        aria-keyshortcuts="Space J K L"
        className="replay"
        disabled={!max}
        onClick={toggle}
      >
        {playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
      </button>
      <button
        className="icon"
        title="Next step (→) · Shift for 10"
        aria-label="Next step"
        aria-keyshortcuts="ArrowRight Shift+ArrowRight"
        onClick={() => select(t + 1)}
      >
        <ChevronRight />
      </button>
      <button
        className="icon"
        title="Latest step (End)"
        aria-label="Latest step"
        aria-keyshortcuts="End"
        onClick={() => select(max)}
      >
        <SkipForward />
      </button>
      <div className="step-label">
        Step
        {jump === undefined ? (
          <button
            title="Jump to step (G)"
            aria-keyshortcuts="G"
            aria-label="Jump to step"
            aria-description={'Current step ' + t}
            onClick={beginJump}
          >
            <b>{t}</b>
          </button>
        ) : (
          <input
            autoFocus
            type="number"
            aria-label="Jump to step"
            min="0"
            max={max}
            value={jump}
            onFocus={(e) => e.target.select()}
            onChange={(e) => setJump(e.target.value)}
            onBlur={finishJump}
            onKeyDown={(e) => {
              if (e.key === 'Escape' || e.key === 'Enter') {
                e.preventDefault()
                e.stopPropagation()
                if (e.key === 'Escape') setJump(undefined)
                else finishJump()
              }
            }}
          />
        )}
        / {max}
      </div>
      <input
        aria-label="Training step"
        type="range"
        min="0"
        max={max || 1}
        value={t}
        style={{
          background: `linear-gradient(to right,var(--accent) ${(100 * t) / (max || 1)}%,#343742 0)`,
        }}
        onChange={(e) => select(Number(e.target.value))}
      />
      {playing === -1 && (
        <span className="reverse-label" title="Reverse replay">
          ◀
        </span>
      )}
      <Pick label="Playback speed" value={speed} set={setSpeed} options={speeds} />
    </div>
  )
}
