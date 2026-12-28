import { Fragment } from 'react'
import {
  Activity,
  ArrowRightToLine,
  BetweenHorizontalStart,
  Box,
  CircleDot,
  Database,
  Grid2x2,
  Layers,
  Rows3,
  Target,
} from 'lucide-react'
import { Op, isBatched } from './abi'
import type { Graph, Tensor } from './graph'
import { operation, role, tensorName } from './graphLayout'

export function shape(p: Tensor, b: number) {
  return [isBatched(p.op) ? b : 0, p.op !== Op.PARAM && p.rows === 1 ? 0 : p.rows, p.cols]
    .filter((x) => x > 0)
    .join(' × ')
}

const symbols: Partial<Record<Op, string>> = {
  [Op.MM]: '×',
  [Op.ADD]: '+',
  [Op.MUL]: '⊙',
  [Op.NEG]: '−',
  [Op.MEAN]: 'μ',
  [Op.SQUARE]: 'x²',
  [Op.NORM]: 'LN',
  [Op.SOFTMAX]: 'σ',
  [Op.SCORES]: 'QK',
  [Op.MIX]: '×',
}
function tensorIcon(p: Tensor) {
  switch (p.op) {
    case Op.INPUT:
      return p.id ? Target : Database
    case Op.PARAM:
      return p.name.startsWith('b') ? Rows3 : Grid2x2
    case Op.PATCH:
      return BetweenHorizontalStart
    case Op.BCE:
      return CircleDot
    case Op.ID:
      return Box
    case Op.POOL:
      return ArrowRightToLine
    default:
      return Activity
  }
}

export function Glyph({ p, group = false }: { p: Tensor; group?: boolean }) {
  const symbol = symbols[p.op]
  const Icon = group ? Layers : tensorIcon(p)
  return (
    <span className="tensor-glyph" aria-hidden="true">
      {!group && symbol ? <span>{symbol}</span> : <Icon />}
    </span>
  )
}

export function Connections({
  g,
  node,
  select,
}: {
  g: Graph
  node: Tensor
  select: (id: number) => void
}) {
  const users = g.nodes.filter((p) => p.from.includes(node.id))
  const join = node.op === Op.ADD ? '+' : node.op === Op.MUL ? '⊙' : node.op === Op.MM ? '×' : ','
  function link(p: Tensor) {
    const label = tensorName(p) + ' #' + p.id
    return (
      <button
        data-role={role(g, p)}
        title={operation(g, p) + ' · ' + label}
        aria-label={'Go to ' + label}
        onClick={() => select(p.id)}
      >
        <span>{tensorName(p)}</span> <small>#{p.id}</small>
      </button>
    )
  }
  return (
    <div className="connections">
      {node.from.length > 0 && (
        <>
          <small>Inputs</small>
          <div>
            {node.from.map((id, i) => (
              <Fragment key={i}>
                {i > 0 && <span>{join}</span>}
                {link(g.nodes[id])}
              </Fragment>
            ))}
          </div>
        </>
      )}
      {users.length > 0 && (
        <>
          <small>Used by</small>
          <div>
            {users.map((p) => (
              <Fragment key={p.id}>{link(p)}</Fragment>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
