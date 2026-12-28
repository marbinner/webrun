// A linear interval for recurrent memory, pp. 1–2. The closed form applies
// when each step feeds the scalar output straight back into the activation.
export function band(x: number, steps = 1) {
  const center = Math.max(-0.75, Math.min(0.75, x))
  const r = x - center
  const inv = 1 / Math.sqrt(1 + 16 * steps * r * r)
  return { value: center + r * inv, slope: inv ** 3 }
}

export function memoryTrace(initial: number, steps: number) {
  let value = initial
  let slope = 1
  return Array.from({ length: steps + 1 }, (_, t) => {
    if (t > 0) {
      value = Math.tanh(value)
      slope *= 1 - value * value
    }
    return { band: band(initial, t), tanh: { value, slope } }
  })
}
