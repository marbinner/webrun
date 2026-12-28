import { useState, useRef, useEffect } from 'react'
import { type Run, configAt } from '../run'
import type { Config } from '../config'
import type { Surface, View, State } from '../engine'
import { validate } from '../graph'
import { inspectionWorker } from '../workers'
import type { Inspector, InspectionEvent } from '../protocol'

type Options = {
  run?: Run
  t: number
  node: number
  tab: string
  playing: boolean
  job: string
  launch: (config: Config, state: State, run: Run) => void
  setError: (message: string) => void
  close: () => void
}
export function useInspection({ run, t, node, tab, playing, job, launch, setError, close }: Options) {
  const [view, show] = useState<View>()
  const [surface, showSurface] = useState<Surface>()
  const [surfaceVisible, setSurfaceVisible] = useState(true)
  const sent = useRef<{ c: Config; start: State } | undefined>(undefined)
  const [tick, setTick] = useState(0)
  const inspector = useRef<Inspector | null>(null)
  const pending = useRef(false)
  const forkPending = useRef(false)
  useEffect(
    () => () => {
      inspector.current?.terminate()
    },
    [],
  )

  const key = `${run?.id}-${t}-${node}-${tab}`
  const currentKey = useRef(key)
  currentKey.current = key
  const inspectorRef = useRef<(d: InspectionEvent) => void>(() => {})
  inspectorRef.current = (d) => {
    pending.current = false
    if (d.type === 'inspectError') {
      sent.current = undefined
      setError(d.message)
      forkPending.current = false
      return
    }
    if (d.type === 'fork') {
      forkPending.current = false
      const payload = forkConfig.current
      if (payload && run && d.key === currentKey.current) launch(payload, d.state, run)
      return
    }
    if (currentKey.current !== d.key) setTick((x) => x + 1)
    else if (d.type === 'surface') showSurface(d.result)
    else show(d.result)
  }
  const forkConfig = useRef<Config | null>(null)
  function requestView(fork?: Config) {
    if (!run?.states.length) return
    if (!inspector.current) {
      const v = inspectionWorker()
      v.onmessage = (e) => inspectorRef.current(e.data)
      v.onerror = (e) => {
        pending.current = false
        forkPending.current = false
        v.terminate()
        sent.current = undefined
        inspector.current = null
        setError(e.message)
      }
      inspector.current = v
    }
    const start = run.states.findLast((s) => s.t <= t)
    if (!start) return
    const original = configAt(run, t)
    const repeat = !pending.current && sent.current?.start === start && sent.current.c === original
    pending.current = true
    sent.current = { start, c: original }
    inspector.current.postMessage({
      type: fork ? 'fork' : tab === 'Playground' ? 'surface' : 'view',
      c: original,
      t,
      id: node,
      key,
      path: run.ancestry?.find((a) => t < a.stop)?.path ?? run.path,
      start: repeat ? undefined : { t: start.t, buf: start.buf },
    })
  }
  useEffect(() => {
    if (
      (tab !== 'Playground' && tab !== 'Graph') ||
      (tab === 'Playground' && !surfaceVisible) ||
      !run?.states.length ||
      pending.current ||
      forkPending.current
    )
      return
    const id = setTimeout(() => requestView(), playing ? 0 : 14)
    return () => clearTimeout(id)
  }, [key, tick, run?.states.length, job, surfaceVisible])
  function fork(config: Config) {
    if (!run) return
    try {
      validate(config)
      close()
      const exact = run.states.find((s) => s.t === t)
      if (exact) launch(config, exact, run)
      else {
        forkPending.current = true
        forkConfig.current = config
        requestView(config)
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return {
    view,
    surface,
    setSurfaceVisible,
    fork,
    clearView: () => {
      show(undefined)
      showSurface(undefined)
      sent.current = undefined
    },
  }
}
