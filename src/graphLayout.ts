import { Op, ops, nonlinear } from './abi'
import type { Graph, Tensor } from './graph'

export const roles = ['Input', 'Parameter', 'Operation', 'Activation', 'Output', 'Loss'] as const
export type Role = (typeof roles)[number]
export function role(g: Graph, p: Tensor): Role {
  if (p.op === Op.INPUT) return 'Input'
  if (p.op === Op.PARAM) return 'Parameter'
  if (p.id === g.output) return 'Output'
  if (p.id >= g.objectiveStart) return 'Loss'
  return nonlinear.has(p.op) ? 'Activation' : 'Operation'
}

export function tensorName(p: Tensor) {
  // Distinguish the broadcast operation from the trainable bias on its left.
  if (p.op === Op.ADD && p.name === 'Bias ' + p.layer) return 'Add bias'
  return p.name
}

export function operation(g: Graph, p: Tensor) {
  switch (p.op) {
    case Op.INPUT:
      return p.id === 0 ? 'Input features' : 'Target labels'
    case Op.PARAM:
      if (p.name.startsWith('R')) return 'Recurrent matrix'
      return p.name.startsWith('W')
        ? 'Weight matrix'
        : p.name.startsWith('b')
          ? 'Bias vector'
          : 'Position embedding'
    case Op.MM:
      return 'Matrix product'
    case Op.ADD:
      return g.nodes[p.from[1]].op === Op.PARAM && g.nodes[p.from[1]].name.startsWith('b')
        ? 'Bias addition'
        : 'Addition'
    case Op.ID:
      return p.rows !== g.nodes[p.from[0]].rows ? 'Reshape' : 'Identity'
    case Op.MEAN:
      return 'Batch mean'
    case Op.BCE:
      return 'Binary cross-entropy'
    case Op.MIX:
      return 'Attention product'
    case Op.SCORES:
      return 'Scaled dot product'
    default:
      return ops[p.op]
  }
}

type Layer = {
  start: Tensor
  steps?: number
  input: number
  output: number
  parameters: number
  members: Tensor[]
  name: string
}

// Group only the affine map and its immediate activation. Residual merges,
// pooling and attention remain explicit, even in the layer overview.
function affineLayers(g: Graph, summary: boolean) {
  const layers = new Map<number, Layer>()
  const uses = new Uint16Array(g.nodes.length)
  for (const t of g.nodes) for (const id of t.from) uses[id]++
  // A recurrent layer owns one set of weights across the unrolled sequence.
  // In the overview fold the input slices into its first projection as well.
  const frames = g.nodes.filter((p) => p.op === Op.ROW)
  for (const matrix of g.params) {
    if (matrix.name !== 'R' + matrix.layer) continue
    const members = g.nodes.filter((p) => p.layer === matrix.layer)
    const [w, b] = members
    const layer = {
      start: members[3],
      steps: frames.length,
      input: w.rows,
      output: w.cols,
      parameters: w.rows * w.cols + b.cols + matrix.rows * matrix.cols,
      members,
      name: ops[members.at(-1)!.op],
    }
    if (summary && matrix.layer === 1) members.unshift(...frames)
    for (const t of members) layers.set(t.id, layer)
  }
  for (const mm of g.nodes) {
    if (mm.op !== Op.MM) continue
    const w = g.nodes[mm.from[1]],
      bias = g.nodes[mm.id + 1],
      add = g.nodes[mm.id + 2]
    if (
      w.op !== Op.PARAM ||
      bias?.op !== Op.PARAM ||
      add?.op !== Op.ADD ||
      add.from[0] !== mm.id ||
      add.from[1] !== bias.id
    )
      continue
    const members = [w, mm, bias, add]
    const next = g.nodes[add.id + 1]
    if (
      next &&
      next.id < g.objectiveStart &&
      add.id !== g.output &&
      next.from[0] === add.id &&
      uses[add.id] === 1 &&
      (nonlinear.has(next.op) || next.op === Op.ID)
    )
      members.push(next)
    const layer = {
      start: mm,
      input: w.rows,
      output: w.cols,
      parameters: w.rows * w.cols + bias.cols,
      members,
      name: mm.name,
    }
    for (const t of members) layers.set(t.id, layer)
  }
  return { layers, uses }
}

export const cardWidth = 202,
  cardHeight = 58
const pitch = cardWidth + 34
const margin = 22
const rowGap = 20,
  layerGap = 30
type Card = { x: number; y: number; tensor: Tensor; members: Tensor[]; title: string }
type Band = { layer: number; y: number; height: number; caption: string; detail: string }
type Wire = { from: number; to: number; path: string; skip: boolean }

// Use the compiler's topological order. Operands enter from the left, the
// forward pass runs down the middle and short unary operations sit on the right.
export function graphLayout(g: Graph, summary: boolean, narrow: boolean) {
  const { layers, uses } = affineLayers(g, summary)
  const cards: Card[] = [],
    bands: Band[] = [],
    wires: Wire[] = []
  const byId = new Map<number, Card>()
  const width = 2 * margin + (narrow ? 1 : 2) * pitch + cardWidth
  function place(
    tensor: Tensor,
    col: number,
    y: number,
    members = [tensor],
    title = tensorName(tensor),
  ) {
    const card = { tensor, x: margin + col * pitch, y, members, title }
    cards.push(card)
    for (const m of members) byId.set(m.id, card)
  }
  const side = (p: Tensor) => p.op === Op.PARAM || (p.op === Op.INPUT && p.id === 1)
  let bottom = 0,
    layerBottom = -1
  for (const p of g.nodes) {
    if (side(p) || byId.has(p.id) || (summary && p.op === Op.ROW)) continue
    const layer = layers.get(p.id)
    const first = layer?.start === p
    const prev = cards.at(-1)
    const inline =
      !narrow &&
      prev &&
      prev.x === margin + pitch &&
      p.from.length === 1 &&
      p.id !== g.objectiveStart &&
      p.from[0] === prev.tensor.id &&
      uses[prev.tensor.id] === 1 &&
      !layer?.steps &&
      (!summary || !layer) &&
      (nonlinear.has(p.op) || p.op === Op.ID || p.op === Op.MEAN)
    if (inline) {
      place(p, 2, prev.y)
      continue
    }
    const gap = first || bottom === layerBottom ? layerGap : rowGap
    const y = bottom ? bottom + gap : 16
    bottom = y + cardHeight
    if (layer && first) {
      const count = summary
        ? 1
        : layer.steps
          ? layer.members.length - 3
          : narrow && layer.members.length === 5
            ? 3
            : 2
      layerBottom = y + count * cardHeight + (count - 1) * rowGap
      bands.push({
        layer: p.layer,
        y: y - 8,
        height: layerBottom - y + 16,
        caption:
          'Layer ' +
          p.layer +
          (layer.steps
            ? ' · RNN × ' + layer.steps
            : summary && layer.members.length === 5
              ? ' · ' + layer.name.replace(/ \d+$/, '')
              : ''),
        detail:
          layer.input +
          ' → ' +
          layer.output +
          ' · ' +
          layer.parameters.toLocaleString('en-US') +
          ' params',
      })
      if (summary) {
        const output = layer.members.at(-1)!
        place(output, 1, y, layer.members, layer.members.length === 5 ? output.name : layer.name)
        continue
      }
    }
    for (const i of p.from) {
      const src = g.nodes[i]
      if (side(src) && !byId.has(i)) place(src, 0, y)
    }
    place(p, 1, y)
  }
  // A custom objective can ignore its target. Keep even unused inputs inspectable.
  for (const p of g.nodes) if (!byId.has(p.id)) place(p, 0, 16)

  const lanes: number[] = []
  for (const dest of cards) {
    const sources = new Set<Card>()
    for (const m of dest.members)
      for (const id of m.from) {
        const source = byId.get(id)!
        if (source !== dest) sources.add(source)
      }
    let slot = 0
    for (const src of sources) {
      let path: string
      const x = src.x + cardWidth / 2,
        y = src.y + cardHeight
      const end = dest.x + cardWidth / 2
      const skip = dest.y > y + layerGap
      if (src.y === dest.y) {
        path = 'M' + (src.x + cardWidth) + ' ' + (src.y + cardHeight / 2) + 'H' + (dest.x - 2)
      } else if (!skip) {
        const mid = (y + dest.y) / 2,
          turn = x > end ? -5 : 5
        path =
          x === end
            ? 'M' + x + ' ' + y + 'V' + (dest.y - 2)
            : `M${x} ${y} V${mid - 5} q0 5 ${turn} 5 H${end - turn} q${turn} 0 ${turn} 5 V${dest.y - 2}`
      } else {
        // Long connections (e.g. residual paths) get separate tracks in the
        // outside gutter. Enter/exit in the gap, never through another card.
        let lane = lanes.findIndex((until) => until <= src.y)
        if (lane < 0) lane = lanes.length
        lanes[lane] = dest.y
        const track = width + lane * 13
        const port = end + 36 + 38 * slot++
        path = `M${x + 36} ${y} v3 q0 6 6 6 H${track - 6} q6 0 6 6 V${dest.y - 19} q0 6 -6 6 H${port + 6} q-6 0 -6 6 V${dest.y - 2}`
      }
      wires.push({ from: src.tensor.id, to: dest.tensor.id, path, skip })
    }
  }
  return {
    cards,
    bands,
    wires,
    byId,
    layers,
    bodyWidth: width,
    width: width + lanes.length * 13 + (lanes.length ? margin : 0),
    height: bottom + 16,
  }
}
export type GraphMap = ReturnType<typeof graphLayout>
