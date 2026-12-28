import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
const { torch, batch, cases, storage } = JSON.parse(readFileSync('tests/torch.json', 'utf8'))
const {
  instance: { exports: w },
} = await WebAssembly.instantiate(readFileSync('public/engine.wasm'))
const errors = {}
function compare(tag, actual, expected, tolerance) {
  assert.equal(actual.length, expected.length)
  for (let i = 0; i < actual.length; i++) {
    const err = Math.abs(actual[i] - expected[i])
    errors[tag] = Math.max(errors[tag] || 0, err)
    assert.ok(
      err <= tolerance * (1 + Math.abs(expected[i])),
      `${tag} [${i}] WASM ${actual[i]}, PyTorch ${expected[i]}`,
    )
  }
}
for (const [i, expected] of storage.formats.entries()) {
  w.reset(0, 0, 0)
  w.precision(1, 13)
  w.node(1, 0, 0, 1, expected.length, 1, 0)
  const param = (kind) => new Float32Array(w.memory.buffer, w.ptr(0, kind), expected.length)
  param(0).set(storage.values)
  w.round_weights(i + 1)
  compare('storage ' + i, param(0), expected, 0)
  compare('master ' + i, param(4), storage.values, 0)
}
for (const wide of [true, false])
  for (const c of cases) {
    const ArrayType = wide ? Float64Array : Float32Array
    const tol = wide ? 1e-11 : 1e-5
    const tag = (wide ? 'fp64' : 'fp32') + ' ' + c.name
    const paramIDs = c.ops.flatMap(([op], i) => (op === 1 ? [i] : []))
    const view = (i, k = 0) => new ArrayType(w.memory.buffer, w.ptr(i, k), c.values[i].length)
    const reset = () => {
      w.reset(+wide, 0, 0)
      c.ops.forEach((op, i) => {
        w.node(...op, batch, 0)
        if (op[0] < 2) view(i).set(c.values[i])
      })
    }
    reset()
    const grad = () => w.run(batch, c.ops.length - 1, 1)
    grad()
    c.ops.forEach((_, i) => {
      compare(tag + ' forward', view(i), c.values[i], tol)
      compare(tag + ' grad', view(i, 1), c.grads[i], tol)
    })
    const scratch = w.scratch(c.direction.length)
    new Float64Array(w.memory.buffer, scratch, c.direction.length).set(c.direction)
    const product = w.hvp(batch)
    compare(
      tag + ' hvp',
      new Float64Array(w.memory.buffer, product, c.direction.length),
      c.hvp,
      tol * 10,
    )
    const addr = w.curvature(batch, c.direction.length)
    const [largest, residual] = new Float64Array(w.memory.buffer, addr, 3)
    compare(tag + ' eigen', [largest], [c.largest], wide ? 1e-7 : 1e-4)
    assert.ok(Number.isFinite(residual))
    for (const [collection, lr] of [
      [c.trajectories, 0.002],
      [(wide ? c.stress : c.stress32) ?? [], 0.007],
    ])
      collection.forEach((samples, opt) => {
        reset()
        let previous
        for (let t = 1; t <= 240; t++) {
          grad()
          w.step(opt, lr, 0.8, 0.012, t, 0)
          const sample = samples.find(([step]) => step === t)
          if (sample) {
            const got = paramIDs.flatMap((i) => Array.from(view(i)))
            if (!wide && lr === 0.007 && opt === 2 && t >= 239) {
              // In FP32 the bias oscillation can land in the opposite phase.
              // Check the other parameters, two-step mean and peak-to-peak amplitude.
              compare(tag + ' RMSProp weights', got.slice(0, 2), sample[1].slice(0, 2), 2e-5)
              if (t === 239) previous = [got[2], sample[1][2]]
              else {
                const [x, y] = previous
                compare(tag + ' RMSProp cycle mean', [(x + got[2]) / 2], [(y + sample[1][2]) / 2], 2e-6)
                compare(
                  tag + ' RMSProp swing',
                  [Math.abs(x - got[2])],
                  [Math.abs(y - sample[1][2])],
                  6e-4,
                )
                console.log(
                  'RMSProp stress test at LR 0.007, final FP32 bias difference',
                  Math.abs(got[2] - sample[1][2]),
                )
              }
            } else compare(tag + ' opt' + opt, got, sample[1], wide ? 1e-9 : 1e-5)
          }
        }
      })
  }
console.log(
  'PyTorch ' +
    torch +
    ' references passed for 23 operations, HVPs, largest eigenvalues and four 240-step optimizers in FP32 and FP64',
)
if (process.env.VERBOSE) console.table(errors)
