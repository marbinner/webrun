// A depth-scaled Gaussian Dip, pp. 1 and 3. Evaluate both kernels and their
// derivatives at r = 0 to measure the linear and higher-order weights.
const B = 3 ** 0.75
const M2 = (3 * Math.sqrt(3)) / 2 - 2
const C = B / Math.SQRT2 - Math.sqrt(M2)

function score(depth: number, alpha: number) {
  let k = 0,
    dk = 1,
    t = 0,
    dt = 1
  for (let i = 0; i < depth; i++) {
    const inv = 1 / Math.sqrt(4 - k * k)
    const f = (1 - alpha) * k + alpha * (M2 + B * B * (inv - 0.5))
    const df = 1 - alpha + alpha * B * B * k * inv ** 3
    const ddf = alpha * B * B * (4 + 2 * k * k) * inv ** 5
    k = f
    dt = df * (dk + dt) + ddf * dk * t
    t = k + df * t
    dk *= df
  }
  return Math.min(dk, 1 - k - dk, dt / (depth + 1), 1 - (t + dt) / (depth + 1))
}

function strength(depth: number) {
  if (depth <= 6) return 0.25
  // Refine the peak of the max-min objective once per depth, before training.
  let lo = 0,
    hi = 0.25
  while (hi - lo > 1e-12) {
    const step = (hi - lo) / 3
    if (score(depth, lo + step) < score(depth, hi - step)) lo += step
    else hi -= step
  }
  return (lo + hi) / 2
}

export type Dip = { alpha: number; a: number; b: number; c: number }
const cache = new Map<number, Dip>()

export function gaussianDip(depth: number): Dip {
  const cached = cache.get(depth)
  if (cached) return cached
  const alpha = strength(depth)
  const dip = { alpha, a: Math.sqrt(1 - alpha), b: B * Math.sqrt(alpha), c: C * Math.sqrt(alpha) }
  cache.set(depth, dip)
  return dip
}

export const fixedDip = gaussianDip(1)
