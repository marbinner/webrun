import type { Trainer, Inspector, Client, TraceRequest, TraceEvent } from './protocol'

export const trainingWorker = (): Trainer =>
  new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
export const inspectionWorker = (): Inspector =>
  new Worker(new URL('./inspect.ts', import.meta.url), { type: 'module' })
export const traceWorker = (): Client<TraceRequest, TraceEvent> =>
  new Worker(new URL('./trace.ts', import.meta.url), { type: 'module' })
