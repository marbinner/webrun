use crate::{graph::*, number::quantize};
#[test]
fn round_formats() {
    assert_eq!(quantize(1. + 1. / 256., 1), 1.);
    assert_eq!(quantize(1. + 3. / 256., 1), 1. + 2. / 128.);
    assert_eq!(quantize(1e8, 3), 448.);
    assert_eq!(quantize(-1e8, 4), -57344.);
    assert_eq!(quantize(1. / 512., 3), 1. / 512.);
    assert_eq!(quantize(1. / 1024., 3), 0.);
    assert_eq!(quantize(2., 5), 1.);
}
fn check(ops: &[(u32, usize, usize, usize, usize)]) {
    let mut g = Graph::<f64>::default();
    let n = 3;
    for &(op, a, b, rows, cols) in ops {
        g.add(
            Node {
                op,
                a,
                b,
                rows,
                cols,
                row_index: 0,
                coefficients: [0.9240918, 0.8711603, 0.3204503, 0.97, 0.015625],
            },
            n,
        );
    }
    let mut indices = vec![];
    for (i, node) in g.nodes.iter().enumerate() {
        for j in 0..node.len(n) {
            g.v[i][j] = ((i * 17 + j * 7 + 1) as f64).sin() * 0.7;
            if node.op == PARAM {
                indices.push((i, j));
            }
        }
    }
    let end = ops.len() - 1;
    g.run(n, end, true);
    let dir: Vec<_> = (0..indices.len()).map(|j| 0.17 * (j as f64 + 1.)).collect();
    let hv = g.lifted(n).hvp(n, &dir);
    let eps = 1e-5;
    for (&(i, j), h) in indices.iter().zip(hv) {
        let grad = g.g[i][j];
        let mut eval = |delta: f64| {
            g.v[i][j] += delta;
            let loss = g.run(n, end, true);
            g.v[i][j] -= delta;
            let d = indices
                .iter()
                .zip(&dir)
                .map(|(&(k, l), v)| g.g[k][l] * v)
                .sum::<f64>();
            (loss, d)
        };
        let (hi, dh) = eval(eps);
        let (lo, dl) = eval(-eps);
        assert!((grad - (hi - lo) / (2. * eps)).abs() < 1e-6);
        assert!(
            (h - (dh - dl) / (2. * eps)).abs() < 1e-5,
            "h={h}, fd={}",
            (dh - dl) / (2. * eps)
        );
        g.run(n, end, true);
    }
}
#[test]
fn bend_gradient_and_hvp() {
    for op in [RATIONAL_BEND, DAMPED_BEND] {
        check(&[
            (INPUT, 0, 0, 1, 2),
            (PARAM, 0, 0, 2, 1),
            (MM, 0, 1, 1, 1),
            (op, 2, 0, 1, 1),
            (SQUARE, 3, 0, 1, 1),
            (MEAN, 4, 0, 1, 1),
        ]);
    }
}
#[test]
fn gaussian_dip_gradient_and_hvp() {
    check(&[
        (INPUT, 0, 0, 1, 2),
        (PARAM, 0, 0, 2, 1),
        (MM, 0, 1, 1, 1),
        (GAUSSIAN_DIP, 2, 0, 1, 1),
        (SQUARE, 3, 0, 1, 1),
        (MEAN, 4, 0, 1, 1),
    ]);
}

#[test]
fn shared_branch() {
    check(&[
        (INPUT, 0, 0, 1, 2),
        (PARAM, 0, 0, 2, 3),
        (MM, 0, 1, 1, 3),
        (PARAM, 0, 0, 1, 3),
        (ADD, 2, 3, 1, 3),
        (TANH, 4, 0, 1, 3),
        (ADD, 5, 4, 1, 3),
        (NORM, 6, 0, 1, 3),
        (MUL, 7, 5, 1, 3),
        (PARAM, 0, 0, 3, 1),
        (MM, 8, 9, 1, 1),
        (INPUT, 0, 0, 1, 1),
        (BCE, 10, 11, 1, 1),
        (MEAN, 12, 0, 1, 1),
    ]);
}
#[test]
fn convolution_attention() {
    check(&[
        (INPUT, 0, 0, 2, 1),
        (PATCH, 0, 0, 2, 3),
        (PARAM, 0, 0, 3, 2),
        (MM, 1, 2, 2, 2),
        (SCORES, 3, 3, 2, 2),
        (SOFTMAX, 4, 0, 2, 2),
        (MIX, 5, 3, 2, 2),
        (POOL, 6, 0, 1, 2),
        (SILU, 7, 0, 1, 2),
        (SQUARE, 8, 0, 1, 2),
        (MEAN, 9, 0, 1, 1),
    ]);
}

#[test]
fn per_edge_contributions_sum_to_shared_adjoint() {
    let mut g = Graph::<f64>::default();
    for (op, a, b) in [
        (INPUT, 0, 0),
        (SQUARE, 0, 0),
        (MUL, 1, 1),
        (ADD, 1, 2),
        (MEAN, 3, 0),
    ] {
        g.add(
            Node {
                op,
                a,
                b,
                rows: 1,
                cols: 1,
                row_index: 0,
                coefficients: [0.; 5],
            },
            3,
        );
    }
    g.v[0].copy_from_slice(&[-1.5, 0., 0.375]);
    g.run(3, 4, true);
    let mut total = [0.; 3];
    for (node, side) in [(2, 0), (2, 1), (3, 0)] {
        g.contribution(node, side, 3);
        for (sum, part) in total.iter_mut().zip(&g.edge) {
            *sum += part
        }
    }
    for (sum, grad) in total.iter().zip(&g.g[1]) {
        assert!((sum - grad).abs() < 1e-12);
    }
}

#[test]
fn stored_weight_stalls_but_momentum_accumulates() {
    let mut g = Graph::<f32>::default();
    g.add(
        Node {
            op: PARAM,
            a: 0,
            b: 0,
            rows: 1,
            cols: 2,
            row_index: 0,
            coefficients: [0.; 5],
        },
        1,
    );
    g.v[0].copy_from_slice(&[1., 2.]);
    g.g[0].copy_from_slice(&[1., 0.]);
    assert_eq!(g.update(0, 0.001, 0.9, 0., 1, 1), 1.);
    assert_eq!(g.v[0], [1., 2.]);
    assert_eq!(g.m[0], [1., 0.]);
    assert_eq!(g.update(0, 0.01, 0.9, 0., 2, 1), 0.);
    assert_eq!(g.m[0], [1.9, 0.]);
    assert!(g.v[0][0] < 1.);
}

#[test]
fn stochastic_rounding_respects_neighbors_and_seed() {
    let x = 1.0 + 0.25 / 128.;
    let mut up = 0;
    for i in 0..65536 {
        let z = crate::number::stochastic_bf16(x, 53, 7, i);
        assert!(z == 1.0 || z == 1.0 + 1. / 128.);
        assert_eq!(z, crate::number::stochastic_bf16(x, 53, 7, i));
        assert_eq!(-z, crate::number::stochastic_bf16(-x, 53, 7, i));
        if z > 1.0 {
            up += 1
        }
    }
    assert!((up as f64 / 65536.0 - 0.25).abs() < 0.01);
}

#[test]
fn master_accumulates_sub_ulp_updates() {
    let mut g = Graph::<f32> {
        master_weights: true,
        ..Default::default()
    };
    g.add(
        Node {
            op: PARAM,
            a: 0,
            b: 0,
            rows: 1,
            cols: 1,
            row_index: 0,
            coefficients: [0.; 5],
        },
        1,
    );
    g.v[0][0] = 1.0;
    g.round_weights(1);
    g.g[0][0] = 1.;
    assert_eq!(g.update(0, 0.001, 0., 0., 1, 1), 1.);
    assert_eq!(g.master[0][0], 0.999);
    assert_eq!(g.v[0][0], 1.);
    assert_eq!(g.update(0, 0.001, 0., 0., 2, 1), 0.);
    assert_eq!(g.v[0][0], 1. - 1. / 256.);
}
