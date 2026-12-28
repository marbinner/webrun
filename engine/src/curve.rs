use crate::graph::*;
use crate::number::{Dual, Real};

// Differentiate the pullback along a parameter direction. Dataset and input
// values have zero tangent. Optimizer and rounding are outside this graph.
impl<T: Real> Graph<T> {
    pub fn lifted(&self, batch: usize) -> Graph<Dual<T>> {
        let mut graph = Graph::<Dual<T>>::default();
        for (i, &node) in self.nodes.iter().enumerate() {
            // The probe never performs an optimizer update.
            graph.allocate(node, batch, false);
            if node.op <= PARAM {
                for (x, y) in self.v[i].iter().zip(&mut graph.v[i]) {
                    y.0 = *x;
                }
            }
        }
        graph
    }
}
impl<T: Real> Graph<Dual<T>> {
    pub fn hvp(&mut self, n: usize, dir: &[f64]) -> Vec<f64> {
        let mut v = dir.iter();
        for (i, node) in self.nodes.iter().enumerate() {
            if node.op == PARAM {
                for x in &mut self.v[i] {
                    x.1 = T::n(*v.next().unwrap())
                }
            }
        }
        self.run(n, self.nodes.len() - 1, true);
        let mut out = Vec::with_capacity(dir.len());
        for (i, node) in self.nodes.iter().enumerate() {
            if node.op == PARAM {
                out.extend(self.g[i].iter().map(|x| x.1.val()))
            }
        }
        out
    }
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
// Largest algebraic Ritz pair on a small symmetric tridiagonal via Jacobi.
#[allow(clippy::needless_range_loop)] // Jacobi rotations update both rows and columns.
fn eigen(diag: &[f64], off: &[f64]) -> (f64, f64) {
    let n = diag.len();
    let mut a = vec![vec![0.; n]; n];
    let mut last = vec![0.; n];
    last[n - 1] = 1.;
    for i in 0..n {
        a[i][i] = diag[i];
        if i > 0 {
            a[i - 1][i] = off[i - 1];
            a[i][i - 1] = off[i - 1];
        }
    }
    for _ in 0..24 {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let q = a[i][j];
                if q.abs() < 1e-14 {
                    continue;
                }
                changed = true;
                let z = (a[j][j] - a[i][i]) / (2. * q);
                let t = z.signum() / (z.abs() + z.hypot(1.));
                let c = 1. / (1. + t * t).sqrt();
                let s = t * c;
                a[i][i] -= q * t;
                a[j][j] += q * t;
                a[i][j] = 0.;
                a[j][i] = 0.;
                for k in 0..n {
                    if k != i && k != j {
                        let (u, v) = (a[k][i], a[k][j]);
                        a[k][i] = c * u - s * v;
                        a[i][k] = a[k][i];
                        a[k][j] = s * u + c * v;
                        a[j][k] = a[k][j];
                    }
                }
                (last[i], last[j]) = (c * last[i] - s * last[j], s * last[i] + c * last[j]);
            }
        }
        if !changed {
            break;
        }
    }
    let m = (0..n).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
    (a[m][m], last[m].abs())
}
/// Shared stopping rule for WASM HVPs and tridiagonal coefficients read from WebGPU.
#[derive(Default)]
pub struct Projection {
    diag: Vec<f64>,
    off: Vec<f64>,
    pub result: [f64; 3],
}

impl Projection {
    /// Append one Lanczos step. Returns true when the iteration should stop.
    pub fn push(&mut self, alpha: f64, beta: f64) -> bool {
        self.diag.push(alpha);
        let steps = self.diag.len();
        if !alpha.is_finite() || !beta.is_finite() {
            self.result = [f64::NAN, f64::NAN, steps as f64];
            return true;
        }
        let (lambda, tail) = eigen(&self.diag, &self.off);
        let residual = beta * tail;
        self.result = [lambda, residual, steps as f64];
        self.off.push(beta);
        beta < 1e-10 || (steps >= 4 && residual < 1e-4 * lambda.abs().max(1e-6))
    }
}

pub fn lanczos(size: usize, iters: usize, mut apply: impl FnMut(&[f64]) -> Vec<f64>) -> [f64; 3] {
    let mut seed = 1729_u32;
    let mut q: Vec<f64> = (0..size)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f64 / 4294967296. - 0.5
        })
        .collect();
    let norm = dot(&q, &q).sqrt();
    for u in &mut q {
        *u /= norm;
    }
    let mut basis = Vec::new();
    let mut projection = Projection::default();
    for _ in 0..iters.min(size) {
        let mut y = apply(&q);
        let alpha = dot(&q, &y);
        basis.push(q);
        for prev in &basis {
            let c = dot(&y, prev);
            for (v, &u) in y.iter_mut().zip(prev) {
                *v -= c * u
            }
        }
        let beta = dot(&y, &y).sqrt();
        if projection.push(alpha, beta) {
            break;
        }
        for v in &mut y {
            *v /= beta
        }
        q = y;
    }
    projection.result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn algebraic() {
        let r = lanczos(3, 3, |x| vec![-9. * x[0], x[1], 2. * x[2]]);
        assert!((r[0] - 2.).abs() < 1e-10);
    }

    #[test]
    fn projection_stops_at_breakdown() {
        let mut p = Projection::default();
        assert!(!p.push(2.0, 1.0));
        assert!(p.push(2.0, 0.0));
        assert!((p.result[0] - 3.0).abs() < 1e-12);
        assert_eq!(p.result[1..], [0.0, 2.0]);
    }

    #[test]
    fn nonfinite_projection_is_not_convergence() {
        for (alpha, beta) in [(f64::NAN, 0.0), (1.0, f64::INFINITY)] {
            let mut p = Projection::default();
            assert!(p.push(alpha, beta));
            assert!(p.result[0].is_nan() && p.result[1].is_nan());
        }
    }
}
