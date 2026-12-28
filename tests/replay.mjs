import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'

// Drive the built workers directly. Compare forward scrubbing and rewinds from
// a single checkpoint with independent, fully recorded states.
export async function checkReplay(page, config) {
  const assets = readdirSync('dist/assets')
  const files = ['worker', 'inspect', 'trace'].map((name) =>
    assets.find((f) => f.startsWith(name + '-')),
  )
  assert.ok(files.every(Boolean))
  const result = await page.evaluate(
    async ({ config, files }) => {
      const c = {
        ...config,
        model: 'MLP',
        record: 'Full',
        precision: 'BF16 + master',
        steps: 8,
        probe: 0,
        backend: 'WASM',
      }
      const workers = files.map(
        (file) => new Worker(new URL('assets/' + file, location.href), { type: 'module' }),
      )
      const [trainer, inspector, trace] = workers
      try {
        const states = []
        function send(worker, data) {
          return new Promise((resolve, reject) => {
            worker.onerror = (e) => reject(Error(e.message))
            worker.onmessage = ({ data }) => {
              if (data.type === 'error' || data.type === 'inspectError' || data.error)
                reject(Error(data.message || data.error))
              else if (worker !== trainer || data.type === 'end') resolve(data)
              else if (data.type === 'progress') states.push(...data.states)
            }
            worker.postMessage(data)
          })
        }
        await send(trainer, { sweep: false, list: [{ id: 1, c }] })
        const inspect = (type, t, id = 2, start = undefined) =>
          send(inspector, { type, c, t, id, key: String(t), path: 'WASM', start })
        const first = await inspect('view', 3, 2, states[0])
        const other = await inspect('view', 3, 3)
        await inspect('surface', 6)
        const forward = await inspect('fork', 7)
        const rewind = await inspect('fork', 2)
        const repeated = await inspect('view', 3)
        const direct = await inspect('view', 3, 2, states[3])
        const formulas = [
          'norm(grad(W1))',
          'norm(update(W1))',
          'norm(stored_update(W1))',
          'norm(samplegrad(W1, 0))',
        ]
        const recorded = await send(trace, {
          c,
          formulas,
          segments: states.map((state) => ({ state, steps: [state.t] })),
        })
        const replayed = await send(trace, {
          c,
          formulas,
          segments: [{ state: states[0], steps: states.map((state) => state.t) }],
        })
        return {
          count: states.length,
          forward: [...forward.state.buf],
          expectedForward: [...states[7].buf],
          rewind: [...rewind.state.buf],
          expectedRewind: [...states[2].buf],
          stats: first.result.stats,
          otherStats: other.result.stats,
          gradients: [first, repeated, direct].map((d) => [...d.result.g]),
          recorded: recorded.rows,
          replayed: replayed.rows,
        }
      } finally {
        workers.forEach((w) => w.terminate())
      }
    },
    { config, files },
  )
  assert.equal(result.count, 9)
  assert.deepEqual(result.forward, result.expectedForward)
  assert.deepEqual(result.rewind, result.expectedRewind)
  assert.deepEqual(result.stats, result.otherStats)
  assert.deepEqual(result.gradients[0], result.gradients[1])
  assert.deepEqual(result.gradients[0], result.gradients[2])
  assert.ok(result.recorded.every((row) => row.values.every(Number.isFinite)))
  assert.deepEqual(result.recorded, result.replayed)
  console.log('Cached inspection, backward scrubbing, forks and batched custom metric replay passed')
}
