import { machine, type Machine } from './engine'
import { checked } from './config'
import { type InspectionRequest, type InspectionEvent, send as post } from './protocol'

const send = post<InspectionEvent>
let token = 0
let cached: { key: string; m: Machine } | undefined
self.onmessage = async ({ data: d }: MessageEvent<InspectionRequest>) => {
  const current = ++token
  try {
    const key = JSON.stringify(d.c)
    if (!cached || cached.key !== key) cached = { key, m: await machine(checked(d.c)) }
    if (current !== token) return
    const m = cached.m
    const result = m.inspect(d.start, d.t, d.id, d.path, d.surface, d.edges)
    if (d.type === 'fork') send({ type: 'fork', state: m.state(d.t), key: d.key })
    else {
      // Inspector outputs are detached copies, independent of the WebAssembly heap.
      const buffers = [
        result.v,
        result.g,
        result.master,
        result.m,
        result.s,
        result.surface,
        ...(result.operands ?? []),
        ...result.edges.map((e) => e.value),
      ]
      send(
        { type: 'view', result, key: d.key },
        buffers.flatMap((b) => (b ? [b.buffer as ArrayBuffer] : [])),
      )
    }
  } catch (error) {
    send({ type: 'inspectError', message: String(error), key: d.key })
  }
}
