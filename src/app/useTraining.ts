import { useRef, useState, useEffect } from 'react'
import { type Run, last, appendProgress, restartRun } from '../run'
import type { State } from '../engine'
import { persist, saveCheckpoint } from '../storage'
import { trainingWorker } from '../workers'
import type { Trainer } from '../protocol'

type Options = { sweep?: boolean; start?: State; previous?: Run; keep?: boolean; priorityCount?: number }
type Callbacks = {
  say: (message: string) => void
  setError: (message: string) => void
  storageError: () => void
  onRollback: (previous: Run, attempt: Run) => void
  onCheckpoint: () => void
}

export function useTraining(
  sweep: Run[],
  { say, setError, storageError, onRollback, onCheckpoint }: Callbacks,
) {
  const w = useRef<Trainer | null>(null)
  const [job, setJob] = useState<'' | 'run' | 'sweep'>('')
  const [paused, setPaused] = useState(false)
  const [sweepIDs, ids] = useState<number[]>([])
  const [rev, refresh] = useState(0)
  useEffect(
    () => () => {
      w.current?.terminate()
    },
    [],
  )

  function handlePause() {
    w.current?.postMessage({ type: 'pause', value: !paused })
    setPaused(!paused)
  }
  function cancel() {
    if (job === 'run' && w.current) {
      w.current.postMessage({ type: 'stop' })
      setPaused(false)
      say('Stopping at the next checkpoint…')
      return
    }
    w.current?.terminate()
    w.current = null
    if (job === 'sweep')
      sweep.forEach((r) => {
        if (!r.done) r.cancelled = true
      })
    setJob('')
    setPaused(false)
    ids([])
    say('Stopped. Completed results kept.')
  }
  function execute(
    list: Run[],
    { sweep: isSweep = false, start, previous, keep = false, priorityCount = 0 }: Options = {},
  ) {
    function rollback() {
      if (previous) onRollback(previous, list[0])
    }
    w.current?.terminate()
    const runner = trainingWorker()
    w.current = runner
    setJob(isSweep ? 'sweep' : 'run')
    setPaused(false)
    setError('')
    const map = new Map(list.map((r) => [r.id, r]))
    let active: number[] | undefined
    let timer = 0
    const repaint = () => {
      if (!timer)
        timer = requestAnimationFrame(() => {
          timer = 0
          if (active && runner === w.current) {
            ids(active)
            active = undefined
          }
          refresh((x) => x + 1)
        })
    }
    function finish() {
      if (runner === w.current) {
        setJob('')
        setPaused(false)
        ids([])
        repaint()
        runner.terminate()
        w.current = null
      }
    }
    runner.onerror = (e) => {
      if (runner !== w.current) return
      rollback()
      for (const r of list)
        if (!r.done) {
          r.error = e.message || 'Training worker failed'
          r.done = true
        }
      setError(e.message || 'Training worker failed')
      finish()
    }
    runner.onmessage = ({ data: d }) => {
      if (w.current !== runner) return
      if (d.type === 'active') {
        if (isSweep) {
          active = d.ids
          repaint()
        }
        return
      }
      if (d.type === 'fallback') {
        say('Using WASM · ' + d.message.replace(/^Error: /, ''))
        return
      }
      if (d.type === 'end') {
        finish()
        return
      }
      if (d.type === 'error') {
        rollback()
        for (const id of d.ids) {
          const r = map.get(id)!
          r.error = d.message
          r.done = true
        }
        setError(d.message)
        repaint()
        return
      }
      const r = map.get(d.id)!
      if (d.type === 'restart') {
        restartRun(r, start, previous)
        return
      }
      appendProgress(r, d, previous)
      if (d.cancelled) say('Stopped at step ' + last(r) + '. Use Train more to continue.')
      if (isSweep && r.done) persist([r]).catch(storageError)
      if (!isSweep && r.done && !r.divergent && (r.id !== 1 || previous))
        saveCheckpoint(r).then(onCheckpoint).catch(storageError)
      repaint()
    }
    // A fork or a new rate needs a fresh update filter. Retain
    // the running minimum and any earlier alarm or event in the prefix.
    let forkMinimum: number | undefined
    if (start && previous?.c.lr !== list[0].c.lr && list[0].c.timing === 'Monitor') {
      forkMinimum = Infinity
      for (const row of list[0].rows) {
        forkMinimum = Math.min(forkMinimum, row.loss)
        if (row.signal?.alarm || row.loss >= 1.1 * forkMinimum) {
          forkMinimum = undefined
          break
        }
      }
      start = { t: start.t, buf: start.buf }
    }
    runner.postMessage({
      list: list.map(({ id, c }) => ({ id, c, keep, forkMinimum })),
      sweep: isSweep,
      start,
      priorityCount,
    })
  }
  return { job, paused, sweepIDs, rev, handlePause, cancel, execute }
}
