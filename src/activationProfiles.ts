import { Op } from './abi'
import { rng } from './data'
import { gaussianDip, fixedDip } from './gaussianDip'

// The plotting code, WASM and both GPU pipelines use these same constants.
export type Coefficients = { a: number; b: number; c: number; alpha: number; mu?: number; d?: number }
type Bend = Coefficients & { mu: number; d: number }

export function centeredHuber(depth: number): Coefficients {
  // Standard-normal mean, variance and mean squared slope of the Huber term.
  const alpha = Math.min(0.1, 0.5 / depth)
  const b = Math.sqrt(alpha / 0.9775599834528067)
  return {
    alpha,
    a: Math.sqrt(1 - b * b * 0.4881157540245058),
    b,
    c: -b * 0.49880067762204433,
  }
}

export function centeredDip(depth: number): Coefficients {
  const alpha = Math.min(0.1, 0.5 / depth)
  const b = 3 ** 0.75 * Math.sqrt(alpha)
  return { alpha, a: Math.sqrt(1 - b * b * (1 / Math.sqrt(3) - 0.5)), b, c: b / Math.SQRT2 }
}

const normal = Array.from({ length: 705 }, (_, i) => {
  const z = (i - 352) / 32
  return { z, weight: Math.exp(-0.5 * z * z) / (32 * Math.sqrt(2 * Math.PI)) }
})

const cache = new Map<number, Coefficients>()
export function momentBalance(depth: number): Coefficients {
  const cached = cache.get(depth)
  if (cached) return cached
  // Over L ideal layers the deviation from unit mean square shrinks by
  // exp(-1/8). Limit the per-layer correction for shallow nets.
  const beta = Math.min(0.02, -Math.expm1(-0.125 / depth))
  const d = 2 * beta
  // k makes the even component mean zero at unit Gaussian input.
  const k = 1 / normal.reduce((sum, { z, weight }) => sum + (weight * z * z) / (1 + d * z * z), 0)
  const params = { alpha: beta, a: k, b: Math.sqrt(beta), c: d }
  cache.set(depth, params)
  return params
}

// Separate a centered even feature and an odd feature orthogonal to x.
// Their derivatives are orthogonal as well. Choose their slope standard
// deviations independently, then restore unit output mean square.
function bendFamily(d: number, even: number, odd: number) {
  const expect = (f: (x: number, w: number) => number) =>
    normal.reduce((sum, { z, weight }) => sum + weight * f(z, 1 / (1 + d * z * z)), 0)
  const t = expect((x, w) => x * x * w)
  const mu = t / expect((_, w) => w)
  const evenSlope = Math.sqrt(expect((x, w) => (2 * x * (1 + d * mu) * w * w) ** 2))
  const oddSlope = Math.sqrt(expect((x, w) => ((1 - d * x * x) * w * w - t) ** 2))
  const evenVariance = expect((x, w) => ((x * x - mu) * w) ** 2)
  const oddVariance = expect((x, w) => (x * (w - t)) ** 2)
  const params = new Map<number, Bend>()
  return (depth: number): Bend => {
    const cached = params.get(depth)
    if (cached) return cached
    const b = odd / (oddSlope * Math.sqrt(depth))
    const c = even / evenSlope
    const variance = b * b * oddVariance + c * c * evenVariance
    // With theta = atan(sqrt(d)*x), the rational part's slope is
    // R cos²(theta) cos(2 theta - phi). Its minimum occurs at (phi-pi)/3.
    const y = (c * (1 + d * mu)) / Math.sqrt(d)
    const phi = Math.atan2(y, b)
    const drop = b * t + Math.hypot(b, y) * Math.cos((Math.PI - phi) / 3) ** 3
    // The cap guarantees a global slope floor of 1 - 0.84 = 0.16.
    const scale = Math.min(1 / Math.sqrt(depth), 0.84 / Math.sqrt(variance + drop * drop))
    const result = {
      a: Math.sqrt(1 - scale * scale * variance) - scale * b * t,
      b: scale * b,
      c: scale * c,
      mu,
      d,
      alpha: scale * scale * (even * even + (odd * odd) / depth),
    }
    params.set(depth, result)
    return result
  }
}

export const rationalBend = bendFamily(1 / 64, 1, 0.75)
export const dampedBend = bendFamily(1 / 16, 0.75, 1.5)

export function activationCoefficients(op: Op, depth: number): Coefficients | undefined {
  switch (op) {
    case Op.GAUSSIAN_DIP:
      return gaussianDip(depth)
    case Op.FIXED_DIP:
      return fixedDip
    case Op.CENTERED_HUBER:
      return centeredHuber(depth)
    case Op.CENTERED_DIP:
      return centeredDip(depth)
    case Op.RATIONAL_BEND:
      return rationalBend(depth)
    case Op.DAMPED_BEND:
      return dampedBend(depth)
    case Op.MOMENT_BALANCE:
      return momentBalance(depth)
  }
}

export const bends = ['Rational Bend', 'Damped Bend'] as const
export const centeredProfiles = ['Moment Balance', 'Centered Huber', 'Centered Dip'] as const
export const studiedActivations = [...bends, ...centeredProfiles] as const
export const profiles = [...studiedActivations, 'Gaussian Dip'] as const
export type Profile = (typeof profiles)[number]

export function profile(name: Profile, depth: number) {
  if (name === 'Rational Bend' || name === 'Damped Bend') {
    const { a, b, c, mu, d } = (name === 'Rational Bend' ? rationalBend : dampedBend)(depth)
    return (x: number) => {
      if (Math.abs(x) > 1e18) return { value: a * x + c / d, slope: a }
      const w = 1 / (1 + d * x * x)
      const u = (b * x + c * (x * x - mu)) * w
      return { value: a * x + u, slope: a + (b + 2 * x * (c - d * u)) * w }
    }
  }
  if (name === 'Moment Balance') {
    const { a: k, b, c: d, alpha: beta } = momentBalance(depth)
    return (x: number) => {
      const w = 1 / (1 + d * x * x)
      const r = k * x * x * w
      const v = b * (r - 1)
      const h = Math.sqrt(1 - beta + beta * k * w * (2 - r))
      const m = 2 * b * k * w * w
      return { value: x * h + v, slope: (1 - beta - v * m) / h + x * m }
    }
  }
  if (name === 'Centered Huber') {
    const { a, b, c } = centeredHuber(depth)
    return (x: number) => {
      const q = Math.max(-2.5, Math.min(2.5, x))
      return { value: a * x + b * q * (x - 0.5 * q) + c, slope: a + b * q }
    }
  }
  const { a, b, c } = name === 'Gaussian Dip' ? gaussianDip(depth) : centeredDip(depth)
  return (x: number) => {
    const dip = b * Math.exp(-0.5 * x * x)
    return { value: a * x + c - dip, slope: a + x * dip }
  }
}

// Propagate moments in an ideal plain network with independent Gaussian
// mixing of unit gain between layers. No trained weights enter this preview.
export function signalTrace(name: Profile, depth: number, initial: number) {
  const f = profile(name, depth)
  let q = initial,
    gain = 1
  const points = [{ value: q, slope: gain }]
  for (let i = 0; i < depth; i++) {
    const scale = Math.sqrt(q)
    let next = 0,
      squaredSlope = 0
    for (const { z, weight } of normal) {
      const { value, slope } = f(z * scale)
      next += weight * value * value
      squaredSlope += weight * slope * slope
    }
    // All curves have unit Gaussian second moment exactly. Do not
    // magnify quadrature error into an apparent drift on a tightly fitted axis.
    q = q === 1 ? 1 : next
    gain *= squaredSlope
    points.push({ value: q, slope: gain })
  }
  return points
}

// Under independent Gaussian weights each preactivation conditional on the
// previous layer is N(0, q). Use shared draws for both curves. Cache one
// Float32 block per displayed layer so dragging a slider reuses the draws.
const paths = 512,
  width = 48
const layers: Float32Array[] = []
function normals(layer: number) {
  if (!layers[layer]) {
    const random = rng(3911 + layer)
    const draw = new Float32Array(paths * width)
    for (let i = 0; i < draw.length; i += 2) {
      const r = Math.sqrt(-2 * Math.log(1 - random()))
      const angle = 2 * Math.PI * random()
      draw[i] = r * Math.cos(angle)
      draw[i + 1] = r * Math.sin(angle)
    }
    layers[layer] = draw
  }
  return layers[layer]
}

export function spreadTrace(name: Profile, depth: number, initial: number) {
  const f = profile(name, depth)
  const q = new Float64Array(paths).fill(initial)
  const points = [{ median: initial, span: 0 }]
  for (let layer = 0; layer < depth; layer++) {
    const z = normals(layer)
    for (let i = 0; i < paths; i++) {
      const scale = Math.sqrt(q[i])
      let sum = 0
      for (let j = i * width; j < (i + 1) * width; j++) {
        const { value } = f(z[j] * scale)
        sum += value * value
      }
      q[i] = sum / width
    }
    // Sort a copy to preserve each path's pairing across layers.
    const sorted = q.slice().sort()
    const quantile = (p: number) => {
      const x = p * (paths - 1),
        lo = Math.floor(x)
      return sorted[lo] + (x - lo) * (sorted[lo + 1] - sorted[lo])
    }
    points.push({ median: quantile(0.5), span: quantile(0.9) - quantile(0.1) })
  }
  return points
}
