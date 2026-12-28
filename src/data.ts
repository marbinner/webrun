import type { Config } from './config'

export function rng(seed: number) {
  let a = seed | 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
export type Point = readonly [number, number, number]

// Sweeps vary the model seed much more often than the dataset. Bound the
// worker-local cache to four train/validation pairs, including custom sweeps.
const samples = new Map<string, readonly Point[]>()
export function data(
  c: Pick<Config, 'dataset' | 'size' | 'noise' | 'dataSeed'>,
  valid = false,
): readonly Point[] {
  const key = [c.dataset, c.size, c.dataSeed, c.noise, valid].join('|')
  const hit = samples.get(key)
  if (hit) return hit
  const u = rng(c.dataSeed + (valid ? 79219 : 0)),
    gauss = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u())
  const result: Point[] = []
  for (let i = 0; i < c.size; i++) {
    let l = i % 2,
      s = l ? 1 : -1,
      x = 0,
      y = 0,
      t = u(),
      a = t * Math.PI
    if (c.dataset === 'Moons') {
      x = (Math.cos(a) - 0.5) * s
      y = (Math.sin(a) - 0.25) * s * 1.35
    }
    if (c.dataset === 'Circles') {
      const r = l ? 1.36 : 0.65
      x = Math.cos(a * 2) * r
      y = Math.sin(a * 2) * r
    }
    if (c.dataset === 'Spirals') {
      a = t * 1.45 * Math.PI + l * Math.PI
      x = Math.cos(a) * (0.12 + 1.5 * t)
      y = Math.sin(a) * (0.12 + 1.5 * t)
    }
    if (c.dataset === 'XOR' || c.dataset === 'Teacher') {
      x = 3.2 * t - 1.6
      y = 3.2 * u() - 1.6
      const score =
        c.dataset === 'XOR'
          ? x * y
          : Math.tanh(3 * x - 2 * y) + Math.tanh(-4 * x - y + 1.1) + Math.tanh(4 * y - 0.7)
      l = Number(score > 0)
    }
    result.push([x + gauss() * c.noise, y + gauss() * c.noise, l])
  }
  if (samples.size >= 8) samples.delete(samples.keys().next().value!)
  samples.set(key, result)
  return result
}
// Each machine reuses a shuffled permutation for every minibatch in its epoch.
// Rebuild it from the seed when scrubbing across epoch boundaries.
const shuffles = new WeakMap<Config, { epoch: number; order: number[] }>()
export function batchIDs(c: Config, step: number) {
  // Seed streams depend only on epoch and run, never on scheduling or probes.
  const first = c.batch * step,
    ids: number[] = []
  let epoch = Math.floor(first / c.size),
    offset = first % c.size
  while (ids.length < c.batch) {
    let cached = shuffles.get(c)
    if (!cached || (c.batch !== c.size && cached.epoch !== epoch)) {
      const order = Array.from({ length: c.size }, (_, i) => i)
      const rand = rng(c.seed + 1337 + Math.imul(epoch, 0x9e3779b9))
      if (c.batch !== c.size)
        for (let i = c.size - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1))
          ;[order[i], order[j]] = [order[j], order[i]]
        }
      cached = { epoch, order }
      shuffles.set(c, cached)
    }
    if (c.batch === c.size) return cached.order
    const stop = Math.min(c.size, offset + c.batch - ids.length)
    if (!ids.length && stop - offset === c.batch) return cached.order.slice(offset, stop)
    for (let i = offset; i < stop; i++) ids.push(cached.order[i])
    offset = 0
    epoch++
  }
  return ids
}
