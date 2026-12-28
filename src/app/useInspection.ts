import { useState, useRef, useEffect } from 'react'
import { type Run, configAt } from '../run'
import type { Config } from '../config'
import type { View, State } from '../engine'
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
    if (currentKey.current === d.key) show(d.result)
    else setTick((x) => x + 1)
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
        inspector.current = null
        setError(e.message)
      }
      inspector.current = v
    }
    const start = run.states.findLast((s) => s.t <= t)
    if (!start) return
    pending.current = true
    const original = configAt(run, t)
    inspector.current.postMessage({
      type: fork ? 'fork' : 'view',
      c: original,
      t,
      id: node,
      key,
      path: run.ancestry?.find((a) => t < a.stop)?.path ?? run.path,
      start,
      surface: tab === 'Playground' && !fork,
      edges: tab === 'Graph',
    })
  }
  useEffect(() => {
    if (
      (tab !== 'Playground' && tab !== 'Graph') ||
      !run?.states.length ||
      pending.current ||
      forkPending.current
    )
      return
    const id = setTimeout(() => requestView(), playing ? 0 : 14)
    return () => clearTimeout(id)
  }, [key, tick, run?.states.length, job])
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

  return { view, fork, clearView: () => show(undefined) }
}
