import { checkpointBlocks } from './abi'
import { type Config, master } from './config'
import type { Graph } from './graph'

// WGSL command IDs. Training and curvature share the first twelve words of each
// uniform block. Changing an option's position in the editor must not change them.
const gpuActivations = new Map([
  ['Tanh', 0],
  ['ReLU', 1],
  ['Sigmoid', 3],
  ['Identity', 5],
  ['Gaussian Dip', 6],
  ['Fixed Dip', 6],
  ['Band 0.75', 7],
  ['Centered Dip', 6],
  ['Centered Huber', 8],
  ['Moment Balance', 9],
  ['Rational Bend', 10],
  ['Damped Bend', 10],
])
const gpuStorage = new Map([
  ['FP32', 0],
  ['BF16', 1],
  ['BF16 + master', 2],
  ['BF16 stochastic', 3],
])
export const chunk = 16

export function compatible(c: Config) {
  return (
    c.timing !== 'Monitor' &&
    ['MLP', 'Linear', 'Deep linear'].includes(c.model) &&
    gpuStorage.has(c.precision) &&
    c.actFormat === 'FP32' &&
    c.gradFormat === 'FP32' &&
    ['SGD', 'AdamW'].includes(c.optimizer) &&
    c.loss !== 'Custom' &&
    (c.model !== 'MLP' || gpuActivations.has(c.activation))
  )
}

function featureCount(c: Config, g: Graph) {
  return g.nodes[0].cols + g.nodes[g.output].cols + (g.layers - 1) * c.width
}

export function denseLayout(c: Config, g: Graph, lanes: number, batch: number) {
  const activation = gpuActivations.get(c.model === 'MLP' ? c.activation : 'Identity')
  const storage = gpuStorage.get(c.precision)
  if (activation === undefined || storage === undefined) throw Error('Unsupported WebGPU configuration')
  // Both shader commands store these five FP32 coefficients at word 16.
  const coeffs = g.nodes.find((p) => p.coefficients)?.coefficients
  const coefficientWords = new Uint32Array(
    new Float32Array(
      coeffs ? [coeffs.a, coeffs.b, coeffs.c, coeffs.mu ?? 0, coeffs.d ?? 0] : [0, 0, 0, 0, 0],
    ).buffer,
  )
  const features = featureCount(c, g)
  const blocks = checkpointBlocks(master(c.precision)).length
  const command = (layer: number) => {
    // The last training command is a loss reduction and uses the readout shape.
    const i = Math.min(layer, g.layers - 1)
    const w = g.params[2 * i]
    const x = i === 0 ? 0 : g.nodes[0].cols + (i - 1) * c.width
    return [
      batch,
      lanes,
      g.count,
      features,
      w.rows,
      w.cols,
      x,
      x + w.rows,
      w.offset,
      layer,
      g.layers,
      activation,
    ]
  }
  return { features, blocks, storage, command, coefficientWords }
}

export function laneLimit(c: Config, g: Graph) {
  const bytes = g.count * 48 + c.batch * (8 * featureCount(c, g) + chunk * 4 * (g.nodes[0].cols + 1))
  return Math.min(32, Math.floor(120e6 / bytes))
}

export function probeMemory(c: Config, g: Graph) {
  if (g.nodes[g.output].cols !== 1 || !c.probe || c.probeFormat === 'FP64') return 0
  const batch = c.probeSize || c.size
  return 16 * batch * featureCount(c, g) + 12 * batch + 4 * g.count * (1 + Math.min(c.iters, g.count))
}
