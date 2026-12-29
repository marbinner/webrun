import type { Config } from './config'
import type { State, Row, View, Surface } from './engine'
import type { Task, Profile } from './execution'

// Only structured-cloneable data crosses a worker boundary. A checkpoint belongs
// to the receiver once its backing buffer has been transferred.
export type Pause = { type: 'pause'; value: boolean }
export type TrainingRequest =
  | Pause
  | { type: 'stop' }
  | {
      type?: 'train'
      list: Task[]
      sweep: boolean
      start?: State
      priorityCount?: number
    }
export type Progress = {
  type: 'progress'
  id: number
  rows: Row[]
  states: State[]
  profile: Profile
  path: string
  done: boolean
  cancelled: boolean
  divergent: boolean
  ms: number
  lanes?: number
}
export type TrainingEvent =
  | Progress
  | { type: 'error'; ids: number[]; message: string }
  | { type: 'active'; ids: number[] }
  | { type: 'fallback'; message: string }
  | { type: 'restart'; id: number }
  | { type: 'end' }

export type LaneRequest =
  | Pause
  | {
      type: 'run'
      task: Task
      threads: number
      reason: string
      calibration?: Profile['calibration']
    }
export type LaneEvent = TrainingEvent | { type: 'ready' }

export type InspectionRequest = {
  type: 'view' | 'fork' | 'surface'
  c: Config
  start?: State
  t: number
  id: number
  key: string
  path: string
}
export type InspectionEvent =
  | { type: 'surface'; result: Surface; key: string }
  | { type: 'fork'; state: State; key: string }
  | { type: 'inspectError'; message: string; key: string }
  | { type: 'view'; result: View; key: string }

export type TraceRequest = {
  c: Config
  segments: { state: State; steps: number[]; after?: State }[]
  formulas: string[]
}
export type TraceEvent =
  { rows: { t: number; values: (number | string | undefined)[] }[] } | { error: string }

export type Runtime = {
  send: (message: TrainingEvent, transfer?: Transferable[]) => void
  yieldUI: () => Promise<void>
  stopping: () => boolean
}

export type Client<Request, Reply> = Pick<Worker, 'terminate' | 'onerror'> & {
  postMessage(data: Request): void
  onmessage: ((event: MessageEvent<Reply>) => void) | null
}
export type Trainer = Client<TrainingRequest, TrainingEvent>
export type Inspector = Client<InspectionRequest, InspectionEvent>

export function send<T>(message: T, transfer: Transferable[] = []) {
  self.postMessage(message, { transfer })
}
