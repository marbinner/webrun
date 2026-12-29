use crate::number::{quantize, stochastic_bf16, Real};
// Numeric ABI shared with src/abi.ts. A tensor is [batch, rows, cols] or a
// parameter [rows,cols]. Matmul shares the right matrix across all examples.
pub const INPUT: u32 = 0;
pub const PARAM: u32 = 1;
pub const MM: u32 = 2;
pub const ADD: u32 = 3;
pub const MUL: u32 = 4;
pub const TANH: u32 = 5;
pub const RELU: u32 = 6;
pub const SIGMOID: u32 = 7;
pub const SILU: u32 = 8;
pub const SIN: u32 = 9;
pub const ID: u32 = 10;
pub const NORM: u32 = 11;
pub const SOFTMAX: u32 = 12;
pub const SCORES: u32 = 13;
pub const MIX: u32 = 14;
pub const POOL: u32 = 15;
pub const PATCH: u32 = 16;
pub const BCE: u32 = 17;
pub const SQUARE: u32 = 18;
pub const MEAN: u32 = 19;
pub const NEG: u32 = 20;
pub const EXP: u32 = 21;
pub const LOG: u32 = 22;
pub const CE: u32 = 23;
pub const HALF_SQUARED: u32 = 24;
pub const GELU: u32 = 25;
pub const GAUSSIAN_DIP: u32 = 26;
pub const FIXED_DIP: u32 = 27;
pub const BAND: u32 = 28;
pub const ROW: u32 = 29;
pub const CENTERED_HUBER: u32 = 30;
pub const CENTERED_DIP: u32 = 31;
pub const MOMENT_BALANCE: u32 = 32;
pub const RATIONAL_BEND: u32 = 33;
pub const DAMPED_BEND: u32 = 34;

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub op: u32,
    pub a: usize,
    pub b: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_index: usize,
    pub coefficients: [f64; 5],
}
impl Node {
    fn rounds_activation(&self) -> bool {
        matches!(
            self.op,
            TANH..=SIN
                | NORM
                | GELU
                | GAUSSIAN_DIP
                | FIXED_DIP
                | BAND
                | CENTERED_HUBER
                | CENTERED_DIP
                | MOMENT_BALANCE
                | RATIONAL_BEND
                | DAMPED_BEND
        )
    }
    pub fn len(&self, n: usize) -> usize {
        self.rows
            * self.cols
            * if self.op == PARAM || self.op == MEAN {
                1
            } else {
                n
            }
    }
}
#[derive(Default)]
pub struct Graph<T> {
    pub nodes: Vec<Node>,
    pub v: Vec<Vec<T>>,
    pub g: Vec<Vec<T>>,
    pub m: Vec<Vec<T>>,
    pub s: Vec<Vec<T>>,
    pub master: Vec<Vec<T>>,
    pub master_weights: bool,
    pub stochastic: bool,
    pub seed: u32,
    pub capture_delta: bool,
    pub edge: Vec<T>,
    pub act_format: u32,
    pub grad_format: u32,
}
impl<T: Real> Graph<T> {
    pub fn add(&mut self, node: Node, batch: usize) {
        self.allocate(node, batch, true)
    }
    pub(super) fn allocate(&mut self, node: Node, batch: usize, optimizer: bool) {
        let n = node.len(batch);
        let p = if optimizer && node.op == PARAM { n } else { 0 };
        self.v.push(vec![T::default(); n]);
        self.g.push(vec![T::default(); n]);
        self.m.push(vec![T::default(); p]);
        self.s.push(vec![T::default(); p]);
        self.master
            .push(vec![T::default(); if self.master_weights { p } else { 0 }]);
        self.nodes.push(node);
    }
    pub fn run(&mut self, n: usize, end: usize, back: bool) -> T {
        for (i, &node) in self.nodes.iter().enumerate().take(end + 1) {
            let size = node.len(n);
            if back {
                self.g[i][..size].fill(T::default());
            }
            if matches!(node.op, INPUT | PARAM) {
                continue;
            }
            let (inputs, rest) = self.v.split_at_mut(i);
            let out = &mut rest[0][..size];
            let a = &inputs[node.a][..self.nodes[node.a].len(n)];
            let b = &inputs[node.b][..self.nodes[node.b].len(n)];
            forward(node, n, a, b, out);
            if self.act_format != 0 && node.rounds_activation() {
                for y in out {
                    *y = T::n(quantize(y.val() as f32, self.act_format) as f64)
                }
            }
        }
        if back {
            self.g[end][0] = T::n(1.);
            for i in (0..=end).rev() {
                let node = self.nodes[i];
                if matches!(node.op, INPUT | PARAM) {
                    continue;
                }
                let (prior, rest) = self.g.split_at_mut(i);
                let d = &mut rest[0][..node.len(n)];
                if self.grad_format != 0 && node.op != MEAN {
                    for y in d.iter_mut() {
                        *y = T::n(quantize(y.val() as f32, self.grad_format) as f64)
                    }
                }
                for side in 0..=usize::from(binary(node.op)) {
                    let j = if side == 0 { node.a } else { node.b };
                    pullback(
                        node,
                        n,
                        side,
                        Inputs::new(&self.nodes, &self.v, i, n, self.act_format),
                        d,
                        &mut prior[j][..self.nodes[j].len(n)],
                    )
                }
            }
        }
        self.v[end][0]
    }
    pub fn contribution(&mut self, i: usize, side: usize, n: usize) {
        let node = self.nodes[i];
        let j = if side == 0 { node.a } else { node.b };
        self.edge.clear();
        self.edge.resize(self.nodes[j].len(n), T::default());
        pullback(
            node,
            n,
            side,
            Inputs::new(&self.nodes, &self.v, i, n, self.act_format),
            &self.g[i][..node.len(n)],
            &mut self.edge,
        );
    }
    pub fn round_weights(&mut self, format: u32) {
        if format == 0 {
            return;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if node.op == PARAM {
                if self.master_weights {
                    self.master[i].copy_from_slice(&self.v[i]);
                }
                for x in &mut self.v[i] {
                    *x = T::n(quantize(x.val() as f32, format) as f64);
                }
            }
        }
    }
    pub fn update(
        &mut self,
        opt: u32,
        lr: f64,
        beta: f64,
        decay: f64,
        step: i32,
        format: u32,
    ) -> f64 {
        let (lr, b, wd) = (T::n(lr), T::n(beta), T::n(decay));
        let one = T::n(1.);
        let correct1 = one - T::n(beta.powi(step));
        let correct2 = one - T::n(0.999_f64.powi(step));
        let mut stalled = 0;
        let mut proposed = 0;
        let mut index = 0;
        for (i, node) in self.nodes.iter().enumerate() {
            if node.op != PARAM {
                continue;
            }
            let (w, g, m, s) = (&mut self.v[i], &self.g[i], &mut self.m[i], &mut self.s[i]);
            for j in 0..w.len() {
                let base = if self.master_weights {
                    self.master[i][j]
                } else {
                    w[j]
                };
                let grad = g[j];
                let delta = match opt {
                    0 => {
                        m[j] = b * m[j] + grad + wd * base;
                        lr * m[j]
                    }
                    1 => {
                        m[j] = b * m[j] + (one - b) * grad;
                        s[j] = T::n(0.999) * s[j] + T::n(0.001) * grad * grad;
                        lr * ((m[j] / correct1) / ((s[j] / correct2).sqrt() + T::n(1e-8))
                            + wd * base)
                    }
                    2 => {
                        let d = grad + wd * base;
                        s[j] = b * s[j] + (one - b) * d * d;
                        lr * d / (s[j].sqrt() + T::n(1e-8))
                    }
                    3 => {
                        let d = grad + wd * base;
                        s[j] += d * d;
                        lr * d / (s[j].sqrt() + T::n(1e-8))
                    }
                    // Custom arithmetic is evaluated by the expression interpreter into s.
                    _ => {
                        m[j] = b * m[j] + grad;
                        std::mem::take(&mut s[j])
                    }
                };
                if self.capture_delta {
                    self.edge.push(-delta);
                }
                let next = base - delta;
                if self.master_weights {
                    self.master[i][j] = next;
                }
                let stored = if format == 0 {
                    next
                } else if self.stochastic {
                    T::n(stochastic_bf16(next.val() as f32, self.seed, step as u32, index) as f64)
                } else {
                    T::n(quantize(next.val() as f32, format) as f64)
                };
                index += 1;
                if delta.val() != 0. {
                    proposed += 1;
                    if stored.val() == w[j].val() {
                        stalled += 1
                    }
                }
                w[j] = stored;
            }
        }
        self.capture_delta = false;
        stalled as f64 / proposed.max(1) as f64
    }
}
fn binary(op: u32) -> bool {
    matches!(op, MM | ADD | MUL | SCORES | MIX | BCE | CE | HALF_SQUARED)
}
#[inline]
fn axpy<T: Real>(y: &mut [T], x: &[T], a: T) {
    for (u, v) in y.iter_mut().zip(x) {
        *u += *v * a
    }
}
// Four independent dot products share each incoming gradient. Keep each
// accumulator in its original order, including for dual and FP64 arithmetic.
#[inline]
fn input_gradient<T: Real>(dx: &mut [T], dy: &[T], weights: &[T]) {
    let c = dy.len();
    let mut inputs = dx.chunks_exact_mut(4);
    let mut rows = weights.chunks_exact(4 * c);
    for (out, block) in inputs.by_ref().zip(rows.by_ref()) {
        let (w0, rest) = block.split_at(c);
        let (w1, rest) = rest.split_at(c);
        let (w2, w3) = rest.split_at(c);
        let mut sums = [T::default(); 4];
        for (j, &d) in dy.iter().enumerate() {
            sums[0] += d * w0[j];
            sums[1] += d * w1[j];
            sums[2] += d * w2[j];
            sums[3] += d * w3[j];
        }
        for (u, v) in out.iter_mut().zip(sums) {
            *u += v
        }
    }
    for (u, w) in inputs
        .into_remainder()
        .iter_mut()
        .zip(rows.remainder().chunks_exact(c))
    {
        *u += dy.iter().zip(w).fold(T::default(), |s, (&d, &v)| s + d * v);
    }
}

// Keep the maximum separate so equal, very large logits still give log(C).
fn log_partition<T: Real>(x: &[T]) -> (T, T) {
    let max = x
        .iter()
        .copied()
        .reduce(|a, b| if a.val() > b.val() { a } else { b })
        .unwrap();
    (
        max,
        x.iter()
            .fold(T::default(), |s, &v| s + (v - max).exp())
            .log(),
    )
}
fn gelu_tanh<T: Real>(x: T) -> T {
    (T::n(0.7978845608028654) * (x + T::n(0.044715) * x * x * x)).tanh()
}

// Value and slope from the same preactivation, including for dual numbers.
fn band<T: Real>(x: T) -> (T, T) {
    let one = T::n(1.);
    if x.val().abs() <= 0.75 {
        return (x, one);
    }
    let sign = T::n(x.val().signum());
    let center = T::n(0.75) * sign;
    let r = x - center;
    // Divide through by |r| on the far shoulders so r² cannot overflow.
    let (tail, inv) = if r.val().abs() > 1. {
        let s = sign / r;
        let magnitude = one / (T::n(16.) + s * s).sqrt();
        (sign * magnitude, s * magnitude)
    } else {
        let inv = one / (one + T::n(16.) * r * r).sqrt();
        (r * inv, inv)
    };
    (center + tail, inv * inv * inv)
}

// At a Huber join the first derivative is continuous. For the curvature
// probe use the one-sided second derivative from inside the quadratic.
fn centered_huber<T: Real>(x: T, [a, b, c, ..]: [T; 5]) -> (T, T) {
    let q = if x.val().abs() <= 2.5 {
        x
    } else {
        T::n(2.5 * x.val().signum())
    };
    (a * x + b * q * (x - T::n(0.5) * q) + c, a + b * q)
}

// v is the even component, x*h the odd one. Differentiating
// (x*h)^2 + v^2 = (1-b^2)*x^2 + b^2 avoids division by x at zero.
fn moment_balance<T: Real>(x: T, [k, b, d, ..]: [T; 5]) -> (T, T) {
    let one = T::n(1.);
    let two = T::n(2.);
    let gain = one - b * b;
    let (w, r) = if x.val().abs() > 1e18 {
        let s = one / x;
        (s * s / (d + s * s), k / (d + s * s))
    } else {
        let w = one / (one + d * x * x);
        (w, k * x * x * w)
    };
    let v = b * (r - one);
    let h = (gain + b * b * k * w * (two - r)).sqrt();
    let m = two * b * k * w * w;
    (x * h + v, (gain - v * m) / h + x * m)
}

// Differentiate (1 + d*x²)u = b*x + c*(x² - mu) implicitly.
// The dual-number implementation also differentiates the slope for HVPs.
fn rational_bend<T: Real>(x: T, [a, b, c, mu, d]: [T; 5]) -> (T, T) {
    if x.val().abs() > 1e18 {
        return (a * x + c / d, a);
    }
    let w = T::n(1.) / (T::n(1.) + d * x * x);
    let u = (b * x + c * (x * x - mu)) * w;
    (a * x + u, a + (b + T::n(2.) * x * (c - d * u)) * w)
}

fn forward<T: Real>(node: Node, n: usize, a: &[T], b: &[T], out: &mut [T]) {
    let c = node.cols;
    let r = node.rows;
    let zero = T::default();
    match node.op {
        MM => {
            let k = b.len() / c;
            if c == 1 {
                for (x, y) in a.chunks_exact(k).zip(out) {
                    *y = x.iter().zip(b).fold(zero, |s, (&u, &w)| s + w * u)
                }
                return;
            }
            out.fill(zero);
            for (x, y) in a.chunks_exact(k).zip(out.chunks_exact_mut(c)) {
                for (u, w) in x.iter().zip(b.chunks_exact(c)) {
                    axpy(y, w, *u)
                }
            }
        }
        ADD if a.len() == out.len() && out.len().is_multiple_of(b.len()) => {
            // Both residual sums and broadcast bias use contiguous rows.
            for (x, y) in a.chunks_exact(b.len()).zip(out.chunks_exact_mut(b.len())) {
                for ((dst, &u), &v) in y.iter_mut().zip(x).zip(b) {
                    *dst = u + v
                }
            }
        }
        MUL if a.len() == out.len() && b.len() == out.len() => {
            for ((dst, &u), &v) in out.iter_mut().zip(a).zip(b) {
                *dst = u * v
            }
        }
        ADD | MUL => {
            for (i, y) in out.iter_mut().enumerate() {
                let x = a[i % a.len()];
                let z = b[i % b.len()];
                *y = if node.op == ADD { x + z } else { x * z }
            }
        }
        NORM | SOFTMAX => {
            for (x, y) in a.chunks_exact(c).zip(out.chunks_exact_mut(c)) {
                if node.op == NORM {
                    let size = T::n(c as f64);
                    let mean = x.iter().fold(zero, |s, &v| s + v) / size;
                    let var = x.iter().fold(zero, |s, &v| s + (v - mean) * (v - mean)) / size;
                    let inv = T::n(1.) / (var + T::n(1e-5)).sqrt();
                    for j in 0..c {
                        y[j] = (x[j] - mean) * inv;
                    }
                } else {
                    let top = x
                        .iter()
                        .copied()
                        .reduce(|p, q| if p.val() > q.val() { p } else { q })
                        .unwrap();
                    let mut sum = zero;
                    for j in 0..c {
                        y[j] = (x[j] - top).exp();
                        sum += y[j];
                    }
                    for u in y {
                        *u = *u / sum
                    }
                }
            }
        }
        SCORES | MIX => {
            let k = a.len() / n / r;
            let scale = if node.op == SCORES {
                T::n(1. / (k as f64).sqrt())
            } else {
                T::n(1.)
            };
            out.fill(zero);
            for h in 0..n {
                for i in 0..r {
                    for j in 0..c {
                        for q in 0..k {
                            let z = if node.op == SCORES {
                                (h * c + j) * k + q
                            } else {
                                (h * k + q) * c + j
                            };
                            out[(h * r + i) * c + j] += a[(h * r + i) * k + q] * b[z] * scale;
                        }
                    }
                }
            }
        }
        POOL => {
            let k = a.len() / out.len();
            out.fill(zero);
            for h in 0..n {
                for t in 0..k {
                    axpy(
                        &mut out[h * c..(h + 1) * c],
                        &a[(h * k + t) * c..(h * k + t + 1) * c],
                        T::n(1. / k as f64),
                    );
                }
            }
        }
        ROW => {
            let offset = node.row_index * c;
            for (x, y) in a.chunks_exact(a.len() / n).zip(out.chunks_exact_mut(c)) {
                y.copy_from_slice(&x[offset..offset + c]);
            }
        }
        PATCH => {
            // Ordered tokens, same padding, kernel width three.
            let k = c / 3;
            out.fill(zero);
            for h in 0..n {
                for i in 0..r {
                    for j in i.saturating_sub(1)..r.min(i + 2) {
                        let dst = (h * r + i) * c + (1 + j - i) * k;
                        out[dst..dst + k].copy_from_slice(&a[(h * r + j) * k..(h * r + j + 1) * k]);
                    }
                }
            }
        }
        CE | HALF_SQUARED => {
            let width = a.len() / n;
            for ((x, y), loss) in a.chunks_exact(width).zip(b.chunks_exact(width)).zip(out) {
                *loss = if node.op == CE {
                    let (max, log_z) = log_partition(x);
                    x.iter()
                        .zip(y)
                        .fold(zero, |s, (&z, &t)| s + t * (log_z - (z - max)))
                } else {
                    x.iter().zip(y).fold(zero, |s, (&z, &t)| {
                        let diff = z - (t - T::n(1. / width as f64));
                        s + T::n(0.5) * diff * diff
                    })
                }
            }
        }
        GAUSSIAN_DIP | FIXED_DIP | CENTERED_DIP => {
            let [linear, amplitude, offset, ..] = node.coefficients.map(T::n);
            for (&x, y) in a.iter().zip(out) {
                *y = linear * x + offset - amplitude * (T::n(-0.5) * x * x).exp();
            }
        }
        MEAN => out[0] = a.iter().fold(zero, |s, &x| s + x) / T::n(a.len() as f64),
        _ => {
            for (i, y) in out.iter_mut().enumerate() {
                let x = a[i];
                *y = match node.op {
                    TANH => x.tanh(),
                    RELU => {
                        if x.val() > 0. {
                            x
                        } else {
                            zero
                        }
                    }
                    SIGMOID => x.sigmoid(),
                    SILU => x * x.sigmoid(),
                    CENTERED_HUBER => centered_huber(x, node.coefficients.map(T::n)).0,
                    MOMENT_BALANCE => moment_balance(x, node.coefficients.map(T::n)).0,
                    RATIONAL_BEND | DAMPED_BEND => rational_bend(x, node.coefficients.map(T::n)).0,
                    BAND => band(x).0,
                    GELU => T::n(0.5) * x * (T::n(1.) + gelu_tanh(x)),
                    SIN => x.sin(),
                    ID => x,
                    NEG => -x,
                    EXP => x.exp(),
                    LOG => x.log(),
                    SQUARE => x * x,
                    BCE => {
                        if x.val() >= 0. {
                            (x - x * b[i]) + (-x).exp().log1p()
                        } else {
                            x.exp().log1p() - x * b[i]
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}
// Only unrounded activations can supply the exact derivative. Edge inspection
// and the ordinary backward pass must make the same choice here.
struct Inputs<'a, T> {
    a: &'a [T],
    b: &'a [T],
    output: Option<&'a [T]>,
}
impl<'a, T> Inputs<'a, T> {
    fn new(nodes: &[Node], v: &'a [Vec<T>], i: usize, n: usize, act_format: u32) -> Self {
        let node = nodes[i];
        let values = |j: usize| &v[j][..nodes[j].len(n)];
        let rounded = act_format != 0 && node.rounds_activation();
        Self {
            a: values(node.a),
            b: values(node.b),
            output: (!rounded).then(|| values(i)),
        }
    }
}
fn pullback<T: Real>(
    node: Node,
    n: usize,
    side: usize,
    Inputs { a, b, output }: Inputs<'_, T>,
    d: &[T],
    dst: &mut [T],
) {
    let c = node.cols;
    let r = node.rows;
    let zero = T::default();
    let one = T::n(1.);
    match node.op {
        MM => {
            let k = b.len() / c;
            if c == 1 {
                if side == 1 {
                    for (x, &g) in a.chunks_exact(k).zip(d) {
                        axpy(dst, x, g)
                    }
                } else {
                    for (dx, &g) in dst.chunks_exact_mut(k).zip(d) {
                        axpy(dx, b, g)
                    }
                }
            } else if side == 1 {
                for (x, dy) in a.chunks_exact(k).zip(d.chunks_exact(c)) {
                    for (u, dw) in x.iter().zip(dst.chunks_exact_mut(c)) {
                        axpy(dw, dy, *u)
                    }
                }
            } else {
                for (dx, dy) in dst.chunks_exact_mut(k).zip(d.chunks_exact(c)) {
                    input_gradient(dx, dy, b);
                }
            }
        }
        ADD if d.len().is_multiple_of(dst.len()) => {
            for row in d.chunks_exact(dst.len()) {
                for (u, &g) in dst.iter_mut().zip(row) {
                    *u += g
                }
            }
        }
        MUL if a.len() == d.len() && b.len() == d.len() => {
            let other = if side == 0 { b } else { a };
            for ((u, &g), &v) in dst.iter_mut().zip(d).zip(other) {
                *u += g * v
            }
        }
        ADD | MUL => {
            let other = if side == 0 { b } else { a };
            for (i, &g) in d.iter().enumerate() {
                let j = i % dst.len();
                dst[j] += if node.op == ADD {
                    g
                } else {
                    g * other[i % other.len()]
                };
            }
        }
        NORM | SOFTMAX => {
            let mut scratch = if output.is_none() {
                vec![zero; c]
            } else {
                Vec::new()
            };
            for (row, ((x, dx), dy)) in a
                .chunks_exact(c)
                .zip(dst.chunks_exact_mut(c))
                .zip(d.chunks_exact(c))
                .enumerate()
            {
                let y = if let Some(out) = output {
                    &out[row * c..(row + 1) * c]
                } else {
                    forward(Node { rows: 1, ..node }, 1, x, &[], &mut scratch);
                    &scratch[..]
                };
                let dot = y.iter().zip(dy).fold(zero, |s, (&u, &g)| s + u * g);
                if node.op == NORM {
                    let size = T::n(c as f64);
                    let mean = x.iter().fold(zero, |s, &v| s + v) / size;
                    let var = x.iter().fold(zero, |s, &v| s + (v - mean) * (v - mean)) / size;
                    let avg = dy.iter().fold(zero, |s, &v| s + v) / size;
                    let inv = one / (var + T::n(1e-5)).sqrt();
                    for j in 0..c {
                        dx[j] += (dy[j] - avg - y[j] * dot / size) * inv
                    }
                } else {
                    for j in 0..c {
                        dx[j] += y[j] * (dy[j] - dot)
                    }
                }
            }
        }
        SCORES | MIX => {
            let k = a.len() / n / r;
            let scale = if node.op == SCORES {
                T::n(1. / (k as f64).sqrt())
            } else {
                one
            };
            for h in 0..n {
                for i in 0..r {
                    for j in 0..c {
                        for q in 0..k {
                            let z = if node.op == SCORES {
                                (h * c + j) * k + q
                            } else {
                                (h * k + q) * c + j
                            };
                            let x = (h * r + i) * k + q;
                            let g = d[(h * r + i) * c + j] * scale;
                            if side == 0 {
                                dst[x] += b[z] * g
                            } else {
                                dst[z] += a[x] * g
                            }
                        }
                    }
                }
            }
        }
        POOL => {
            let k = dst.len() / d.len();
            for h in 0..n {
                for t in 0..k {
                    axpy(
                        &mut dst[(h * k + t) * c..(h * k + t + 1) * c],
                        &d[h * c..(h + 1) * c],
                        T::n(1. / k as f64),
                    );
                }
            }
        }
        ROW => {
            let offset = node.row_index * c;
            for (dx, dy) in dst.chunks_exact_mut(a.len() / n).zip(d.chunks_exact(c)) {
                axpy(&mut dx[offset..offset + c], dy, one);
            }
        }
        PATCH => {
            let k = c / 3;
            for h in 0..n {
                for i in 0..r {
                    for j in i.saturating_sub(1)..r.min(i + 2) {
                        let src = (h * r + i) * c + (1 + j - i) * k;
                        axpy(
                            &mut dst[(h * r + j) * k..(h * r + j + 1) * k],
                            &d[src..src + k],
                            one,
                        );
                    }
                }
            }
        }
        GAUSSIAN_DIP | FIXED_DIP | CENTERED_DIP => {
            // Differentiate from the preactivation even when the output was rounded.
            let [linear, amplitude, ..] = node.coefficients.map(T::n);
            for ((u, &x), &g) in dst.iter_mut().zip(a).zip(d) {
                *u += (linear + x * (amplitude * (T::n(-0.5) * x * x).exp())) * g;
            }
        }
        TANH | SIGMOID | EXP if output.is_some() => {
            for ((u, &y), &g) in dst.iter_mut().zip(output.unwrap()).zip(d) {
                let factor = match node.op {
                    TANH => one - y * y,
                    SIGMOID => y * (one - y),
                    _ => y,
                };
                *u += factor * g;
            }
        }
        CE | HALF_SQUARED => {
            let width = a.len() / n;
            for (i, (dx, &dy)) in dst.chunks_exact_mut(width).zip(d).enumerate() {
                let x = &a[i * width..(i + 1) * width];
                let y = &b[i * width..(i + 1) * width];
                if node.op == CE {
                    let (max, log_z) = log_partition(x);
                    let sum = y.iter().fold(zero, |s, &v| s + v);
                    for j in 0..width {
                        let logp = x[j] - max - log_z;
                        dx[j] += dy
                            * if side == 0 {
                                logp.exp() * sum - y[j]
                            } else {
                                -logp
                            };
                    }
                } else {
                    for j in 0..width {
                        let grad = dy * (x[j] - (y[j] - T::n(1. / width as f64)));
                        dx[j] += if side == 0 { grad } else { -grad };
                    }
                }
            }
        }
        MEAN => {
            let scale = d[0] / T::n(dst.len() as f64);
            for u in dst {
                *u += scale
            }
        }
        _ => {
            for (i, u) in dst.iter_mut().enumerate() {
                let x = a[i];
                let z = match node.op {
                    TANH => {
                        let y = x.tanh();
                        one - y * y
                    }
                    RELU => {
                        if x.val() > 0. {
                            one
                        } else {
                            zero
                        }
                    }
                    SIGMOID => {
                        let y = x.sigmoid();
                        y * (one - y)
                    }
                    SILU => {
                        let y = x.sigmoid();
                        y + x * y * (one - y)
                    }
                    CENTERED_HUBER => centered_huber(x, node.coefficients.map(T::n)).1,
                    MOMENT_BALANCE => moment_balance(x, node.coefficients.map(T::n)).1,
                    RATIONAL_BEND | DAMPED_BEND => rational_bend(x, node.coefficients.map(T::n)).1,
                    BAND => band(x).1,
                    GELU => {
                        let h = gelu_tanh(x);
                        T::n(0.5)
                            * (one
                                + h
                                + x * (one - h * h)
                                    * T::n(0.7978845608028654)
                                    * (one + T::n(3. * 0.044715) * x * x))
                    }
                    SIN => x.cos(),
                    ID => one,
                    NEG => -one,
                    EXP => x.exp(),
                    LOG => one / x,
                    SQUARE => x + x,
                    BCE => {
                        if side == 0 {
                            x.sigmoid() - b[i]
                        } else {
                            -x
                        }
                    }
                    _ => unreachable!(),
                };
                *u += z * d[i];
            }
        }
    }
}
