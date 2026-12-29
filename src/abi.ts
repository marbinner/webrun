// Numbers crossing the Rust/WASM boundary. Keep these independent of UI ordering.
// tests/engine.mjs checks the operation codes against engine/src/graph.rs.
export const Op = {
  INPUT: 0,
  PARAM: 1,
  MM: 2,
  ADD: 3,
  MUL: 4,
  TANH: 5,
  RELU: 6,
  SIGMOID: 7,
  SILU: 8,
  SIN: 9,
  ID: 10,
  NORM: 11,
  SOFTMAX: 12,
  SCORES: 13,
  MIX: 14,
  POOL: 15,
  PATCH: 16,
  BCE: 17,
  SQUARE: 18,
  MEAN: 19,
  NEG: 20,
  EXP: 21,
  LOG: 22,
  CE: 23,
  HALF_SQUARED: 24,
  GELU: 25,
  GAUSSIAN_DIP: 26,
  FIXED_DIP: 27,
  BAND: 28,
  ROW: 29,
  CENTERED_HUBER: 30,
  CENTERED_DIP: 31,
  MOMENT_BALANCE: 32,
  RATIONAL_BEND: 33,
  DAMPED_BEND: 34,
} as const
export type Op = (typeof Op)[keyof typeof Op]
export const ops: Record<Op, string> = {
  [Op.INPUT]: 'Input',
  [Op.PARAM]: 'Parameter',
  [Op.MM]: 'MatMul',
  [Op.ADD]: 'Add',
  [Op.MUL]: 'Multiply',
  [Op.TANH]: 'Tanh',
  [Op.RELU]: 'ReLU',
  [Op.SIGMOID]: 'Sigmoid',
  [Op.SILU]: 'SiLU',
  [Op.SIN]: 'Sin',
  [Op.ID]: 'Identity',
  [Op.NORM]: 'Layer norm',
  [Op.SOFTMAX]: 'Softmax',
  [Op.SCORES]: 'Scaled QKᵀ',
  [Op.MIX]: 'Attention × V',
  [Op.POOL]: 'Mean pool',
  [Op.PATCH]: '1D patches',
  [Op.BCE]: 'Logit BCE',
  [Op.SQUARE]: 'Square',
  [Op.MEAN]: 'Mean',
  [Op.NEG]: 'Negate',
  [Op.EXP]: 'Exp',
  [Op.LOG]: 'Log',
  [Op.CE]: 'Softmax cross-entropy',
  [Op.HALF_SQUARED]: 'Half-squared error',
  [Op.GELU]: 'GELU',
  [Op.GAUSSIAN_DIP]: 'Gaussian Dip',
  [Op.FIXED_DIP]: 'Fixed Dip',
  [Op.BAND]: 'Band 0.75',
  [Op.ROW]: 'Sequence row',
  [Op.CENTERED_HUBER]: 'Centered Huber',
  [Op.CENTERED_DIP]: 'Centered Dip',
  [Op.MOMENT_BALANCE]: 'Moment Balance',
  [Op.RATIONAL_BEND]: 'Rational Bend',
  [Op.DAMPED_BEND]: 'Damped Bend',
}

export const activationOps = {
  Tanh: Op.TANH,
  ReLU: Op.RELU,
  SiLU: Op.SILU,
  Sigmoid: Op.SIGMOID,
  Sin: Op.SIN,
  GELU: Op.GELU,
  'Gaussian Dip': Op.GAUSSIAN_DIP,
  'Fixed Dip': Op.FIXED_DIP,
  'Band 0.75': Op.BAND,
  'Centered Huber': Op.CENTERED_HUBER,
  'Centered Dip': Op.CENTERED_DIP,
  'Moment Balance': Op.MOMENT_BALANCE,
  'Rational Bend': Op.RATIONAL_BEND,
  'Damped Bend': Op.DAMPED_BEND,
  Identity: Op.ID,
}
export const nonlinear = new Set<Op>([...Object.values(activationOps), Op.SOFTMAX])
nonlinear.delete(Op.ID)
export const optimizerCodes = { SGD: 0, AdamW: 1, RMSProp: 2, AdaGrad: 3, Custom: 4 }
export const storageCodes = { FP32: 0, BF16: 1, FP16: 2, 'FP8 E4M3': 3, 'FP8 E5M2': 4, INT8: 5 }

export const BufferKind = { Value: 0, Gradient: 1, Momentum: 2, SecondMoment: 3, Master: 4 } as const
export type BufferKind = (typeof BufferKind)[keyof typeof BufferKind]

// Checkpoints are concatenated parameter-sized blocks. Gradients are recomputed.
const ordinary = [BufferKind.Value, BufferKind.Momentum, BufferKind.SecondMoment] as const
const withMaster = [...ordinary, BufferKind.Master] as const
export const checkpointBlocks = (master: boolean) => (master ? withMaster : ordinary)

export const isBatched = (op: Op) => op !== Op.PARAM && op !== Op.MEAN
