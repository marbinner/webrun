// One z slice per independent model. Offsets are in words except for the
// dynamic uniform offset. One slot describes one step in the submitted chunk.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  slot: u32, bf16: u32, adam: u32, loss: u32,
  coefA: f32, coefB: f32, coefC: f32, mu: f32,
  coefD: f32, sampleWidth: u32,
  // vec4 alignment puts the first boundary at word 24.
  boundaries: array<vec4u, 9>,
}

struct Settings {
  rate: f32, beta: f32, decay: f32, correction1: f32, correction2: f32, noise: u32,
}

@group(0) @binding(0) var<uniform> c: Command;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> signal: array<f32>;
@group(0) @binding(3) var<storage, read_write> delta: array<f32>;
@group(0) @binding(4) var<storage, read> samples: array<f32>;
@group(0) @binding(5) var<storage, read> config: array<Settings>;
@group(0) @binding(6) var<storage, read_write> scratch: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> metrics: array<vec4f>;

fn stateOffset(lane:u32) -> u32 {
  return lane * c.params * select(3u,4u,c.bf16 == 2u);
}

fn roundWeight(x: f32, noise:u32, index:u32) -> f32 {
  if c.bf16 == 0u { return x; }
  // Bias by half a BF16 unit minus one plus the retained low bit for ties to even.
  let v = bitcast<u32>(x);
  if c.bf16 == 3u {
    var r = noise ^ (index * 0x85ebca6bu);
    r = (r ^ (r >> 16u)) * 0x7feb352du;
    r = (r ^ (r >> 15u)) * 0x846ca68bu;
    r ^= r >> 16u;
    return bitcast<f32>((v + (r & 65535u)) & 0xffff0000u);
  }
  return bitcast<f32>((v + 32767u + ((v >> 16u) & 1u)) & 0xffff0000u);
}

fn sigmoid(x: f32) -> f32 { return 1. / (1. + exp(-x)); }

fn activation(x: f32, index: u32) -> f32 {
  switch c.activation {
    case 0u: { return tanh(x); }
    case 1u: { return max(0., x); }
    case 3u: { return sigmoid(x); }
    case 6u: {
      // Save the slope in the unused adjoint slot until backprop reaches it.
      let dip = c.coefB * exp(-0.5 * x * x);
      delta[index] = c.coefA + x * dip;
      return c.coefA * x + c.coefC - dip;
    }
    case 7u: {
      if abs(x) <= 0.75 { delta[index] = 1.; return x; }
      // Beyond this point both the tail correction and slope round away
      // in FP32. Avoid overflow when squaring a large preactivation.
      if abs(x) > 1e18 { delta[index] = 0.; return sign(x); }
      let center = clamp(x, -0.75, 0.75);
      let r = x - center;
      let inv = inverseSqrt(1. + 16. * r * r);
      delta[index] = inv * inv * inv;
      return center + r * inv;
    }
    case 8u: {
      let q = clamp(x, -2.5, 2.5);
      delta[index] = c.coefA + c.coefB * q;
      return c.coefA * x + c.coefB * q * (x - 0.5 * q) + c.coefC;
    }
    case 9u: {
      let k = c.coefA;
      let b = c.coefB;
      let gain = 1. - b*b;
      if abs(x) > 1e18 {
        delta[index] = sqrt(gain);
        return x*sqrt(gain) + b*(k/c.coefC - 1.);
      }
      let w = 1./(1. + c.coefC*x*x);
      let r = k*x*x*w;
      let v = b*(r - 1.);
      let h = sqrt(gain + b*b*k*w*(2.-r));
      let m = 2.*b*k*w*w;
      delta[index] = (gain-v*m)/h + x*m;
      return x*h + v;
    }
    case 10u: {
      let result = bend(x);
      delta[index] = result.y;
      return result.x;
    }
    default: { return x; }
  }
}

fn derivative(index: u32) -> f32 {
  let y = signal[index];
  switch c.activation {
    case 0u: { return 1. - y * y; }
    case 1u: { return select(0., 1., y > 0.); }
    case 3u: { return y * (1. - y); }
    case 6u, 7u, 8u, 9u, 10u: { return delta[index]; }
    default: { return 1.; }
  }
}

fn feature(lane: u32, b: u32) -> u32 {
  return (lane * c.batch + b) * c.features;
}

fn inputSlot(lane: u32, b: u32) -> u32 {
  return ((c.slot * c.lanes + lane) * c.batch + b) * c.sampleWidth;
}

@compute @workgroup_size(8, 8)
fn forward(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  let b = id.y;
  let lane = id.z;
  if j >= c.outputs || b >= c.batch { return; }

  let offset = stateOffset(lane) + c.param;
  let f = feature(lane, b);
  let t = inputSlot(lane, b);
  var z = state[offset + c.inputs * c.outputs + j];
  for (var i = 0u; i < c.inputs; i++) {
    var x = signal[f + c.x + i];
    if c.layer == 0u { x = samples[t + i]; }
    z += x * state[offset + i * c.outputs + j];
  }

  if c.layer + 1u == c.depth {
    if c.outputs > 1u {
      signal[f + c.y + j] = z;
      return;
    }
    let label = samples[t + 2u];
    let y = sigmoid(z);
    var cost = max(z, 0.) - label * z + log(1. + exp(-abs(z)));
    var grad = y - label;
    if c.loss == 1u {
      cost = grad * grad;
      grad *= 2. * y * (1. - y);
    }
    signal[f + c.y] = cost;
    delta[f + c.y] = grad / f32(c.batch);
  } else {
    signal[f + c.y + j] = activation(z, f + c.y + j);
  }
}

// All logits must be available before normalizing. Each invocation owns a
// complete example, so no inter-workgroup synchronization is necessary.
@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3u) {
  let b = id.x;
  if b >= c.batch { return; }
  let f = feature(id.z,b) + c.y;
  let label = u32(samples[inputSlot(id.z,b) + c.sampleWidth - 1u]);
  var peak = signal[f];
  for (var j=1u; j<c.outputs; j++) { peak = max(peak, signal[f+j]); }
  var sum = 0.;
  for (var j=0u; j<c.outputs; j++) { sum += exp(signal[f+j] - peak); }
  var cost = 0.;
  var dot = 0.;
  let n = f32(c.outputs);
  for (var j=0u; j<c.outputs; j++) {
    let y = select(0.,1.,j==label);
    let z = signal[f+j];
    let p = exp(z-peak)/sum;
    let err = p-y;
    var grad = err;
    if c.loss == 2u {
      grad = z-(y-1./n);
      cost += 0.5*grad*grad;
    } else if c.loss == 1u {
      cost += err*err/n;
      dot += p*err;
      grad = p;
    } else if j==label { cost = log(sum)-(z-peak); }
    delta[f+j]=grad;
  }
  for (var j=0u; j<c.outputs; j++) {
    var g = delta[f+j];
    if c.loss == 1u { g *= 2.*(g-select(0.,1.,j==label)-dot)/n; }
    delta[f+j]=g/f32(c.batch);
  }
  signal[f] = cost;
}

// The preceding layer needs its adjoint before update can overwrite this layer.
@compute @workgroup_size(8, 8)
fn backward(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let b = id.y;
  let lane = id.z;
  if i >= c.inputs || b >= c.batch { return; }

  let f = feature(lane, b);
  let w = stateOffset(lane) + c.param + i * c.outputs;
  var g = 0.;
  for (var j = 0u; j < c.outputs; j++) {
    g += delta[f + c.y + j] * state[w + j];
  }
  delta[f + c.x + i] = g * derivative(f + c.x + i);
}

// One invocation per parameter. Biases follow the weight matrix contiguously.
@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x;
  let lane = id.z;
  if k >= (c.inputs + 1u) * c.outputs { return; }

  let i = k / c.outputs;
  let j = k % c.outputs;
  var grad = 0.;
  for (var b = 0u; b < c.batch; b++) {
    let f = feature(lane, b);
    var x = 1.;
    if i < c.inputs {
      if c.layer == 0u { x = samples[inputSlot(lane, b) + i]; }
      else { x = signal[f + c.x + i]; }
    }
    grad += delta[f + c.y + j] * x;
  }

  storeUpdate(lane, k, grad);
}

fn storeUpdate(lane:u32, k:u32, grad:f32) {
  let idx = stateOffset(lane) + c.param + k;
  let opt = config[c.slot * c.lanes + lane];
  let visible = state[idx];
  var w = visible;
  if c.bf16 == 2u { w = state[idx + c.params * 3u]; }
  let old = state[idx + c.params];
  var change = 0.;
  if c.adam == 1u {
    let m = old * opt.beta + grad * (1. - opt.beta);
    let v = state[idx + c.params * 2u] * 0.999 + 0.001 * grad * grad;
    state[idx + c.params] = m;
    state[idx + c.params * 2u] = v;
    change = opt.rate * (m / opt.correction1 / (sqrt(v / opt.correction2) + 1e-8) + opt.decay * w);
  } else {
    let m = old * opt.beta + grad + opt.decay * w;
    state[idx + c.params] = m;
    change = opt.rate * m;
  }
  if c.bf16 == 2u { state[idx + c.params * 3u] = w - change; }
  let newW = roundWeight(w - change, opt.noise, c.param + k);
  state[idx] = newW;
  scratch[lane * c.params + c.param + k] = vec4f(
    grad * grad, visible * visible,
    select(0., 1., change != 0. && newW == visible),
    select(0., 1., change != 0.)
  );
}

// One workgroup per (layer, lane), plus one for the loss. The parameter
// offsets include the end of the last layer. Reduction order stays unchanged.
fn boundary(layer: u32) -> u32 {
  return c.boundaries[layer / 4u][layer % 4u];
}
var<workgroup> tmp: array<vec4f, 128>;
@compute @workgroup_size(128)
fn reduce(@builtin(local_invocation_index) i: u32, @builtin(workgroup_id) group: vec3u) {
  let lane = group.z;
  var v = vec4f(0.);
  let layer = group.x;
  if layer == c.depth {
    for (var j = i; j < c.batch; j += 128u) {
      v.x += signal[feature(lane, j) + c.y] / f32(c.batch);
    }
  } else {
    let end = boundary(layer + 1u);
    for (var k = boundary(layer) + i; k < end; k += 128u) {
      v += scratch[lane * c.params + k];
    }
  }

  tmp[i] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s = s / 2u) {
    if i < s { tmp[i] += tmp[i + s]; }
    workgroupBarrier();
  }
  if i == 0u {
    metrics[(c.slot * c.lanes + lane) * (c.depth + 1u) + layer] = tmp[0];
  }
}

// Hidden matrices share tiles in workgroup memory. The three orientations
// compute XW, D W^T, and X^T D. The latter fuses the optimizer into the store.
var<workgroup> left: array<f32, 256>;
var<workgroup> right: array<f32, 256>;

fn tiled(id:vec3u, local:vec3u, mode:u32) {
  let row = id.y;
  let col = id.x;
  let lane = id.z;
  let u = local.x;
  let v = local.y;
  let i = v * 16u + u;
  let offset = stateOffset(lane) + c.param;
  let inner = select(select(c.inputs, c.outputs, mode == 1u), c.batch, mode == 2u);
  let width = select(c.outputs, c.inputs, mode == 1u);
  let height = select(c.batch, c.inputs + 1u, mode == 2u);
  var sum = 0.;
  if mode == 0u && col < width { sum = state[offset + c.inputs*c.outputs + col]; }
  for(var start = 0u; start < inner; start += 16u) {
    let k = start + u;
    let j = start + v;
    var a = 0.;
    var b = 0.;
    if row < height && k < inner {
      if mode == 0u { a = signal[feature(lane,row) + c.x + k]; }
      else if mode == 1u { a = delta[feature(lane,row) + c.y + k]; }
      else if row == c.inputs { a = 1.; }
      else { a = signal[feature(lane,k) + c.x + row]; }
    }
    if col < width && j < inner {
      if mode == 0u { b = state[offset + j * c.outputs + col]; }
      else if mode == 1u { b = state[offset + col * c.outputs + j]; }
      else { b = delta[feature(lane,j) + c.y + col]; }
    }
    left[i] = a;
    right[i] = b;
    workgroupBarrier();
    for(var z = 0u; z < 16u; z++) { sum += left[v*16u+z] * right[z*16u+u]; }
    workgroupBarrier();
  }
  if row >= height || col >= width { return; }
  let f = feature(lane,row);
  if mode == 0u { signal[f + c.y + col] = activation(sum, f + c.y + col); }
  else if mode == 1u { delta[f+c.x+col] = sum * derivative(f+c.x+col); }
  else { storeUpdate(lane, row*c.outputs+col, sum); }
}
@compute @workgroup_size(16,16)
fn tileForward(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) local:vec3u) {
  tiled(id, local, 0u);
}
@compute @workgroup_size(16,16)
fn tileBackward(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) local:vec3u) {
  tiled(id, local, 1u);
}
@compute @workgroup_size(16,16)
fn tileUpdate(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) local:vec3u) {
  tiled(id, local, 2u);
}
