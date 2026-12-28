import { cpu } from './cpu'
import { send as post, type LaneRequest, type LaneEvent } from './protocol'
let paused = false
const send = post<LaneEvent>
async function yieldUI() {
  do {
    await new Promise((resolve) => setTimeout(resolve, paused ? 30 : 0))
  } while (paused)
}
self.onmessage = async ({ data: d }: MessageEvent<LaneRequest>) => {
  if (d.type === 'pause') {
    paused = d.value
    return
  }
  try {
    await cpu(d.task, { ...d, sweep: true }, { send, yieldUI, stopping: () => false })
  } catch (e) {
    send({ type: 'error', ids: [d.task.id], message: String(e) })
  }
  send({ type: 'ready' })
}
