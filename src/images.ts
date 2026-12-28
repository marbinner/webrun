import type { Config } from './config'
import { rng } from './data'

type Source = { file: string; side: number; channels: number; labels: string[] }
export const imageSources: Record<string, Source> = {
  MNIST: {
    file: 'mnist',
    side: 28,
    channels: 1,
    labels: Array.from({ length: 10 }, (_, i) => String(i)),
  },
  'Fashion-MNIST': {
    file: 'fashion',
    side: 28,
    channels: 1,
    labels: [
      'T-shirt',
      'Trouser',
      'Pullover',
      'Dress',
      'Coat',
      'Sandal',
      'Shirt',
      'Sneaker',
      'Bag',
      'Boot',
    ],
  },
  'CIFAR-10': {
    file: 'cifar10',
    side: 32,
    channels: 3,
    labels: ['Airplane', 'Car', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse', 'Ship', 'Truck'],
  },
}
export const imageNames = Object.keys(imageSources)
export function imageShape(c: Config) {
  const src = imageSources[c.dataset]
  if (!src) return
  const pool = c.resolution === 'Native' ? 1 : c.resolution === 'Half' ? 2 : 4
  const side = src.side / pool
  return { ...src, pool, original: src.side, side, features: side * side * src.channels }
}
export const validationSize = (c: Config) => (imageSources[c.dataset] ? Math.min(1000, c.size) : c.size)
export const imagePath = (dataset: string) => 'datasets/' + imageSources[dataset].file + '-v1.bin'

// Assets are loaded only in workers that need them. Class is the row index
// modulo ten. Rows 0..4099 and 4100..5099 have disjoint source indices.
const files = new Map<string, Uint8Array>()
export function registerImages(dataset: string, bytes: Uint8Array) {
  const s = imageSources[dataset]
  if (bytes.length !== 5100 * s.side * s.side * s.channels)
    throw Error('Invalid ' + dataset + ' data file')
  files.set(dataset, bytes)
}
export async function prepareImages(c: Config) {
  if (!imageSources[c.dataset] || files.has(c.dataset)) return
  const response = await fetch(self.location.origin + import.meta.env.BASE_URL + imagePath(c.dataset), {
    cache: 'force-cache',
  })
  if (!response.ok) throw Error('Could not load ' + c.dataset + ' training data')
  registerImages(c.dataset, new Uint8Array(await response.arrayBuffer()))
}
type Shape = NonNullable<ReturnType<typeof imageShape>>
export type Images = {
  rows: (Float32Array | Float64Array)[]
  ids: number[]
  length: number
  shape: Shape
}
const cache = new Map<string, { train: Images; test: Images }>()
export function imageSets(c: Config) {
  const shape = imageShape(c)
  if (!shape) return
  const key = [c.dataset, c.resolution, c.timing, c.size, c.dataSeed, c.precision === 'FP64'].join('|')
  const hit = cache.get(key)
  if (hit) return hit
  const bytes = files.get(c.dataset)
  if (!bytes) throw Error('Load the image data before constructing a machine')
  const { channels, features, original, pool } = shape
  const Type = c.precision === 'FP64' ? Float64Array : Float32Array
  const sums = new Float64Array(channels),
    squares = new Float64Array(channels)
  function sample(n: number, offset: number, perClass: number, seed: number): Images {
    const random = rng(seed)
    const indices = Array.from({ length: 10 }, (_, label) => {
      const order = Array.from({ length: perClass }, (_, i) => offset + 10 * i + label)
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1))
        ;[order[i], order[j]] = [order[j], order[i]]
      }
      return order
    })
    const ids = Array.from({ length: n }, (_, i) => indices[i % 10][Math.floor(i / 10)])
    const rows = ids.map((id, index) => {
      const x = new Type(features)
      const start = id * original * original * channels
      let at = 0
      for (let y = 0; y < original; y += pool)
        for (let col = 0; col < original; col += pool)
          for (let k = 0; k < channels; k++) {
            let v = 0
            for (let a = 0; a < pool; a++)
              for (let b = 0; b < pool; b++)
                v += bytes![start + ((y + a) * original + col + b) * channels + k]
            v /= pool * pool
            x[at++] = v
            if (!offset && index < c.size) {
              sums[k] += v
              squares[k] += v * v
            }
          }
      return x
    })
    return { ids, rows, length: n, shape: shape! }
  }
  // Reserve up to 40 unused training rows for paired forcing trials. Keep
  // them out of standardization, batchIDs, validation and Hessian probes.
  const train = sample(
    c.size + (c.timing === 'Monitor' ? Math.min(4100 - c.size, 40) : 0),
    0,
    410,
    c.dataSeed,
  )
  train.length = c.size
  const test = sample(validationSize(c), 4100, 100, c.dataSeed + 79219)
  const n = (c.size * features) / channels
  const mean = sums.map((s) => s / n)
  const inv = squares.map((s, k) => 1 / Math.sqrt(Math.max(1e-12, s / n - mean[k] ** 2)))
  for (const set of [train, test])
    for (const x of set.rows)
      for (let j = 0; j < features; j++) x[j] = (x[j] - mean[j % channels]) * inv[j % channels]
  const pair = { train, test }
  if (cache.size >= 2) cache.delete(cache.keys().next().value!)
  cache.set(key, pair)
  return pair
}

export function imagePreview(c: Config, test: Images) {
  const { original, channels } = test.shape
  const stride = original * original * channels
  const pixels = new Uint8Array(10 * stride)
  const raw = files.get(c.dataset)!
  for (let i = 0; i < 10; i++)
    pixels.set(raw.subarray(test.ids[i] * stride, (test.ids[i] + 1) * stride), i * stride)
  return pixels
}
