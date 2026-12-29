# Numerical checks and performance

## Reproduce the checks

Run `npm test` after [local setup](../README.md#develop-locally). It runs the Rust
tests, compiles the actual SIMD WebAssembly module, compares it with a checked-in
PyTorch reference and drives the production site in Chromium. No Python dependency
ships with the app or the normal test suite.

The independent [reference generator](../tests/reference.py) uses CPU PyTorch
2.8.0 and automatic differentiation. To regenerate [the fixtures](../tests/torch.json)
in an isolated environment, run these commands from the repository root.

```sh
uv venv /tmp/webrun-torch --python 3.12
uv pip install --python /tmp/webrun-torch/bin/python 'torch==2.8.0+cpu' numpy \
  --extra-index-url https://download.pytorch.org/whl/cpu
/tmp/webrun-torch/bin/python tests/reference.py
VERBOSE=1 node tests/reference.mjs
```

Four small graphs cover 23 operations, including shared inputs,
attention, token convolution and normalization. The suite compares each
node's forward value and adjoint, a Hessian-vector product and the largest
algebraic eigenvalue against an explicitly constructed dense Hessian.
A binary model exercises SGD, AdamW, RMSProp and AdaGrad for 240 steps at
two learning rates. Separate cases check BF16, FP16 and both FP8 casts.

The [Gaussian Dip checks](../tests/engine.mjs) compare the coefficients with
the numerical table in *A depth-scaled Gaussian Dip* and test forward values,
adjoints and INT8 activation storage. A [Rust test](../engine/src/tests.rs)
checks gradients and Hessian-vector products against central differences.
The browser suite compares both dip variants across WASM and WebGPU with
12 and 32 hidden layers. FP32 rounding can accumulate across updates,
especially in deep networks. Use the same backend for matched comparisons.

The [activation checks](../tests/engine.mjs) compare Rational Bend, Damped Bend, Moment Balance,
Centered Huber and Centered Dip outputs and derivatives with WASM at four
depths, exercise custom graphs with INT8 activation storage and verify the
Moment Balance sign identity and predicted mean squares. The
[browser checks](../tests/browser.mjs) compare WebGPU training and curvature
with WASM for both scalar and tiled kernels. The [workspace tests](../tests/workspace.mjs)
load the three showcases and exercise their paired plots and sweep previews.

The bend tests integrate moments and slope variance on a second grid,
check the global slope minimum, and verify paired finite-width traces.
The update diagnostics use matrices with known singular values, including
rectangular, rank-deficient, zero and extremely scaled examples. A prescribed
next checkpoint tests that the stored difference takes precedence over a
hypothetical optimizer update. Browser checks exercise matrix selection,
rank and step selectors and all three activation previews.

The [Band checks](../tests/engine.mjs) compare the scalar formula with 100
repeated WASM steps, including both joins, and check the tanh example in
*A linear interval for recurrent memory*. They test orthogonal initialization,
coordinate order, shared weights and gradients through time. The browser suite
checks both interactive previews and compares Band MLPs across WASM and WebGPU.

The [image and timing tests](../tests/studies.mjs) check the ten-class
losses directly from logits. They compare gradients and Hessian-vector
products with central differences in FP64 across MLP, CNN, RNN and
transformer graphs, including a two-layer Band RNN on MNIST. The timing test resumes the detector before the
alarm, compares every untreated loss to the original run and checks
the four requested shifts, matched edit norms and common noise draws.
The [browser tests](../tests/browser.mjs) compare WebGPU and WASM losses
and gradient norms on ten-class models when a GPU adapter is available.

The [test](../tests/reference.mjs) accepts an absolute difference of
at most `tolerance × (1 + |reference|)`.

| Quantity | FP32 tolerance | FP64 tolerance |
| --- | ---: | ---: |
| Forward and backward | 1e-5 | 1e-11 |
| Hessian-vector product | 1e-4 | 1e-10 |
| Largest eigenvalue on fixtures | 1e-4 | 1e-7 |
| Optimizer trajectory | 1e-5 | 1e-9 |

**One exception matters for exact comparisons.** With FP32 RMSProp, learning
rate 0.007, smoothing 0.8 and decay 0.012, the final bias oscillates in opposite
phases in Webrun and PyTorch. Its step-240 difference was about 0.00695.
The test reports that difference and checks the last two steps' other weights
(2e-5), cycle mean (2e-6) and peak-to-peak amplitude (6e-4). The lower rate
of 0.002 uses ordinary pointwise checks. These are regression tests on small
graphs. Large networks and short Lanczos probes can have much larger errors.

[Engine tests](../tests/engine.mjs) compare trajectories with and without
observations and split training across fresh WASM instances for all 12
precision profiles. [Browser tests](../tests/browser.mjs) exercise replay,
saved checkpoints, panel layouts and comparisons. On a WebGPU device they
also compare batched and independent runs, WASM and WebGPU training and
curvature, and final state buffers after resumed vs uninterrupted training.
For the latter, the schedule is constant, the backend stays fixed, and the
test includes FP32, stochastic BF16 and BF16 with an FP32 master copy.

## Timing experiments

The following historical measurements used Chrome 159 on Linux with an Intel Meteor
Lake GPU. The [benchmark](../tests/benchmark.mjs) runs the packaged training
worker twice, first without curvature, then with it. Times include worker
startup, model setup, training, validation and result transfers. They exclude
painting the results table and writing sweep checkpoints to IndexedDB.

| Experiment | Updates per run | Examples | Batch | Max iterations | Without probes | With probes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [All 2,304 configurations, shortened](../benchmarks/matrix-fast.json) | 3 | 32 | 16 | 4 | 20.88 s | 47.38 s |
| [48-run pilot](../benchmarks/pilot-timing.json) | 250 | 512 | 64 | 8 | 25.65 s | 47.11 s |

All runs completed in both modes and the largest observed final loss
difference was zero. The 2,304-run test covers configuration breadth. The
full 250-update matrix has yet to be timed. These are single measurements
on one machine. Use **Performance** for a short comparison on your hardware.

```sh
FAST=1 BACKEND=WebGPU WEBRUN_VULKAN=1 RESULT=matrix-local.json npm run benchmark
PRESET=Pilot BACKEND=WebGPU WEBRUN_VULKAN=1 RESULT=pilot-local.json npm run benchmark
# Longer 2,304 × 250 comparison
BACKEND=WebGPU WEBRUN_VULKAN=1 RESULT=full-local.json npm run benchmark
```

Omit `WEBRUN_VULKAN` to use the browser's default graphics configuration.
Set `BACKEND=WASM` to measure CPU execution. The UI's per-run profile starts
with graph setup after device selection and calibration. GPU lanes share wall
time. Worker pauses count toward wall time. The standalone browser benchmark
reports elapsed time including startup for each device and probe setting.

## Compare builds

Use [the comparison script](../tests/compare.mjs) with two production builds.
Save the original build directory before editing the source, then rerun the
build on the new version. Each directory serves its own WASM module.

```sh
npm run build
baseline=$(mktemp -d)
cp -a dist/. "$baseline/"
# After the change
npm run build
WEBRUN_BASELINE="$baseline" WEBRUN_VULKAN=1 node tests/compare.mjs
WEBRUN_DIST="$baseline" node tests/interaction.mjs
node tests/interaction.mjs
```

The script alternates build order across four rounds. Each timed sweep starts
a fresh worker and runs 96 eight-update MLPs. It uses two hidden layers,
widths 16 and 96, three datasets, FP32 and BF16 weights, 64 examples and
batches of 32. Curvature uses 32 samples and four Lanczos iterations every
four steps when enabled. The script compares all recorded rows within each
backend, including loss, gradients, validation and curvature.

The [interaction check](../tests/interaction.mjs) moves the pointer over
a chart in a 10,000-step run. It measures the time to update the displayed
step in the DOM for 40 moves after five warmups. It excludes display scanout.

### Measured changes

These [individual timings](../benchmarks/efficiency.json) compare the optimized
build with `61d63d0` on an Intel Core Ultra 5 135U with integrated graphics,
Chrome 159 and Linux. Each time is the median wall time for one 96-run
sweep, including worker startup and transfers. All recorded rows matched
exactly between builds on the same backend.

| Backend | Hessian probes | Previous | Optimized | Less time |
| --- | --- | ---: | ---: | ---: |
| WASM | Off | 2,176 ms | 1,144 ms | 47% |
| WASM | Every 4 steps | 2,374 ms | 1,622 ms | 32% |
| WebGPU | Off | 2,050 ms | 1,708 ms | 17% |
| WebGPU | Every 4 steps | 3,425 ms | 2,730 ms | 20% |

Chart hover latency fell from 32.7 to 8.3 ms at the median. A second pass
with reversed build order measured 23.3 and 7.3 ms. Background load varied
during the tests. Timings on other devices and workloads can differ. A trial
with more concurrent GPU lanes showed highly variable performance under
load, so the production build retains the existing concurrency limit.

## Weight storage experiment

[Sweep results](../benchmarks/precision.csv) for **Compare precision** use a
two-hidden-layer tanh MLP on moons, SGD without momentum, batch 64 and 250
updates. Every configuration uses WASM. Each cell below is the median final
validation loss for widths 8 and 32 crossed with seeds 1 and 2.

| Weight storage | η = 0.001 | η = 0.1 |
| --- | ---: | ---: |
| FP32 | 0.5199 | 0.2539 |
| BF16 | 0.6347 | 0.2554 |
| BF16 with FP32 master | 0.5198 | 0.2539 |
| BF16 stochastic | 0.5190 | 0.2542 |
| FP8 E4M3 with FP32 master | 0.5202 | 0.2538 |

At the lower rate, direct BF16 storage had a higher median loss. An FP32
master can accumulate small changes even when the forward copy is unchanged
for several steps. Compare `at(master(W1), 0)` with `at(W1, 0)` on a master
run to see this. Four observations per cell are exploratory.

```sh
WEBRUN_PRECISION=precision-local.csv node tests/browser.mjs
```
