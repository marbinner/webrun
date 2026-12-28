import { machine, type Machine, type State } from './engine'
import { checked } from './config'
import { type InspectionRequest, type InspectionEvent, send as post } from './protocol'

const send = post<InspectionEvent>
let token = 0
type Cursor = {
  key: string
  m: Machine
  start: State
  t: number
  summary?: ReturnType<Machine['graphSummary']>
}
let cursor: Cursor | undefined

// Only one checkpoint is resident. A new run, phase or source checkpoint
// always sends its buffer. Forward scrubbing reuses the already replayed prefix.
async function seek(d: InspectionRequest, current: number) {
  const key = JSON.stringify(d.c)
  if (d.start) {
    const start = d.start
    let m: Machine
    if (cursor?.key === key) {
      m = cursor.m
      m.load(start)
    } else {
      m = await machine(checked(d.c), start)
      if (current !== token) return
    }
    cursor = { key, m, start, t: start.t }
  }
  if (!cursor || cursor.key !== key) throw Error('Missing replay checkpoint')
  const { m, start, t } = cursor
  if (d.t !== t) {
    if (d.t < t) m.load(start)
    m.advance(d.t < t ? start.t : t, d.t)
    cursor.t = d.t
    cursor.summary = undefined
  }
  return cursor
}

self.onmessage = async ({ data: d }: MessageEvent<InspectionRequest>) => {
  const current = ++token
  try {
    const position = await seek(d, current)
    if (!position || current !== token) return
    const { m, start } = position
    if (d.type === 'fork') {
      const state = m.state(d.t)
      send({ type: 'fork', state, key: d.key }, [state.buf.buffer as ArrayBuffer])
    } else if (d.type === 'surface') {
      position.summary = undefined
      const result = m.decisionSurface(d.t)
      send({ type: 'surface', result, key: d.key }, [result.surface.buffer as ArrayBuffer])
    } else {
      position.summary ??= m.graphSummary(d.t)
      const result = m.inspect(position.summary, d.id, d.path, start.t)
      const buffers = [
        result.v,
        result.g,
        result.master,
        result.m,
        result.s,
        ...(result.operands ?? []),
        ...result.edges.map((e) => e.value),
      ]
      send(
        { type: 'view', result, key: d.key },
        buffers.flatMap((b) => (b ? [b.buffer as ArrayBuffer] : [])),
      )
    }
  } catch (error) {
    if (current !== token) return
    cursor = undefined
    send({ type: 'inspectError', message: String(error), key: d.key })
  }
}
