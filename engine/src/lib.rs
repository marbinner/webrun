mod curve;
mod graph;
mod number;
use curve::lanczos;
use graph::*;
use number::Real;
use std::cell::RefCell;

// One engine per worker instance. JS receives offsets into exported linear
// memory. Never hold a typed array across calls that grow WASM memory.
#[derive(Default)]
struct State {
    single: Graph<f32>,
    double: Graph<f64>,
    wide: bool,
    scratch: Vec<f64>,
    probe: [f64; 3],
}
thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}
macro_rules! using {
    ($g:ident,$ex:expr) => {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            if s.wide {
                let $g = &mut s.double;
                $ex
            } else {
                let $g = &mut s.single;
                $ex
            }
        })
    };
}
#[no_mangle]
pub extern "C" fn reset(wide: u32, act: u32, grad: u32) {
    STATE.with(|s| {
        *s.borrow_mut() = State {
            wide: wide != 0,
            ..State::default()
        }
    });
    using!(g, {
        g.act_format = act;
        g.grad_format = grad
    });
}
#[no_mangle]
pub extern "C" fn precision(mode: u32, seed: u32) {
    using!(g, {
        g.master_weights = mode == 1;
        g.stochastic = mode == 2;
        g.seed = seed;
    });
}
#[no_mangle]
pub extern "C" fn node(
    op: u32,
    a: usize,
    b: usize,
    rows: usize,
    cols: usize,
    batch: usize,
    row_index: usize,
) {
    using!(
        g,
        g.add(
            Node {
                op,
                a,
                b,
                rows,
                cols,
                row_index,
                coefficients: [0.; 5],
            },
            batch
        )
    );
}
// Attach the same frozen coefficients used by the plots and GPU to the
// just-created activation. Lifted graphs copy them into curvature probes.
#[no_mangle]
pub extern "C" fn coefficients(a: f64, b: f64, c: f64, mu: f64, d: f64) {
    using!(
        g,
        g.nodes.last_mut().unwrap().coefficients = [a, b, c, mu, d]
    );
}
#[no_mangle]
pub extern "C" fn ptr(i: usize, kind: u32) -> usize {
    using!(
        g,
        match kind {
            0 => g.v[i].as_mut_ptr(),
            1 => g.g[i].as_mut_ptr(),
            2 => g.m[i].as_mut_ptr(),
            3 => g.s[i].as_mut_ptr(),
            _ => g.master[i].as_mut_ptr(),
        } as usize
    )
}
#[no_mangle]
pub extern "C" fn run(batch: usize, end: usize, back: u32) -> f64 {
    using!(g, g.run(batch, end, back != 0).val())
}
#[no_mangle]
pub extern "C" fn edge(i: usize, side: usize, n: usize) -> usize {
    using!(g, {
        g.contribution(i, side, n);
        g.edge.as_ptr() as usize
    })
}
#[no_mangle]
pub extern "C" fn step(opt: u32, lr: f64, beta: f64, decay: f64, t: i32, format: u32) -> f64 {
    using!(g, g.update(opt, lr, beta, decay, t, format))
}
#[no_mangle]
pub extern "C" fn round_weights(format: u32) {
    using!(g, g.round_weights(format))
}
#[no_mangle]
pub extern "C" fn curvature(n: usize, iters: usize) -> usize {
    let result = using!(g, {
        let p = g
            .nodes
            .iter()
            .filter(|x| x.op == PARAM)
            .map(|x| x.len(n))
            .sum();
        let mut h = g.lifted(n);
        lanczos(p, iters, |v| h.hvp(n, v))
    });
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        state.probe = result;
        state.probe.as_ptr() as usize
    })
}
#[no_mangle]
pub extern "C" fn sumsq(i: usize, kind: u32, n: usize) -> f64 {
    using!(g, {
        let x = if kind == 0 { &g.v[i] } else { &g.g[i] };
        let mut sum = 0.0;
        for v in &x[..g.nodes[i].len(n)] {
            let v = v.val();
            sum += v * v;
        }
        sum
    })
}

// Scratch ABI for numerical checks and the tridiagonal eigensolve after GPU Lanczos.
#[no_mangle]
pub extern "C" fn scratch(n: usize) -> usize {
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        state.scratch.resize(n, 0.);
        state.scratch.as_ptr() as usize
    })
}
#[no_mangle]
pub extern "C" fn hvp(n: usize) -> usize {
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        state.scratch = if state.wide {
            state.double.lifted(n).hvp(n, &state.scratch)
        } else {
            state.single.lifted(n).hvp(n, &state.scratch)
        };
        state.scratch.as_ptr() as usize
    })
}
#[no_mangle]
pub extern "C" fn ritz(n: usize) -> usize {
    STATE.with(|s| {
        let mut state = s.borrow_mut();
        let mut projection = curve::Projection::default();
        for pair in state.scratch[..2 * n].chunks_exact(2) {
            if projection.push(pair[0], pair[1]) {
                break;
            }
        }
        state.probe = projection.result;
        state.probe.as_ptr() as usize
    })
}

// Observer-only capture of the optimizer proposal before parameter rounding.
#[no_mangle]
pub extern "C" fn capture(enabled: u32) -> usize {
    using!(g, {
        if enabled != 0 {
            g.edge.clear();
            g.capture_delta = true;
        }
        g.edge.as_ptr() as usize
    })
}

#[cfg(test)]
mod tests;
