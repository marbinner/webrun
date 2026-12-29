import { Op } from './abi'
import { gaussianDip, fixedDip } from './gaussianDip'

// The three coefficients a,b,c are shared by WASM and WebGPU. Alpha records
// the strength for display (the mean-square contraction β for Moment Balance).
export type Coefficients = { a: number; b: number; c: number; alpha: number }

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
    case Op.MOMENT_BALANCE:
      return momentBalance(depth)
  }
}

export const studiedActivations = ['Moment Balance', 'Centered Huber', 'Centered Dip'] as const
export const profiles = [...studiedActivations, 'Gaussian Dip'] as const
export type Profile = (typeof profiles)[number]

export function profile(name: Profile, depth: number) {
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
    // All four curves have unit Gaussian second moment exactly. Do not
    // magnify quadrature error into an apparent drift on a tightly fitted axis.
    q = q === 1 ? 1 : next
    gain *= squaredSlope
    points.push({ value: q, slope: gain })
  }
  return points
}
