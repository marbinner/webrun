import { cpu } from './cpu'
let paused = false
const send = (message: unknown, transfer: Transferable[] = []) => self.postMessage(message, { transfer })
async function yieldUI() {
  do {
    await new Promise((resolve) => setTimeout(resolve, paused ? 30 : 0))
  } while (paused)
}
self.onmessage = async ({ data: d }) => {
  if (d.type === 'pause') {
    paused = d.value
    return
  }
  try {
    await cpu(d.task, true, send, yieldUI, d.reason, d.threads, undefined, d.calibration)
  } catch (e) {
    send({ type: 'error', ids: [d.task.id], message: String(e) })
  }
  send({ type: 'ready' })
}
