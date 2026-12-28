import { machine, type State } from './engine'
import { branches, type Alarm } from './timing'
import type { Config } from './config'

export type Trial = { c: Config; at: State; alarm: Alarm; method: string; alpha: number }
self.onmessage = async ({ data: { c, at, alarm, method, alpha } }: MessageEvent<Trial>) => {
  try {
    const m = await machine(c, at)
    self.postMessage({ results: branches(m, at, alarm, method, alpha) })
  } catch (e) {
    self.postMessage({ error: String(e) })
  }
}
