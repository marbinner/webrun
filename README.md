# Webrun

[Open Webrun](https://marbinner.github.io/webrun/) · [Pilot results](benchmarks/pilot.csv) · [Design plan](PLAN.md)

Webrun is a neural network playground for comparing short training runs and
inspecting the steps where they differ. Training, validation, curvature
estimation and visualization all run in your browser. The site serves static
files, including the fonts, worker and WebAssembly module.

![Webrun showing the two moons decision boundary, loss, gradient norm and Hessian eigenvalue at step 300](docs/playground.png)

## Try an experiment

1. **Playground** opens with a 300-step MLP on two moons. Drag across a plot
   to see the decision boundary at the same step. The arrow keys move one
   step at a time. Use **Fork** to try a different learning rate with the
   same parameters and optimizer state.
2. **Sweeps** opens with a 24-run comparison of learning rates, widths and
   seeds. Start **Quick**, click a heatmap cell and compare the trajectories.
   Choose **Replay** on a row to train that configuration with history.
3. In **Graph**, select a weight or intermediate tensor. Switch from
   **Value** to **Gradient**, inspect an individual entry or pin it and scrub
   forward. A shared tensor also offers the gradient contribution from each
   consuming operation.
4. To compare storage precision, choose **Pilot** in Sweeps. Select **Paired
   Δ loss** for the difference in validation loss between simulated BF16 and
   FP32 with every other setting held fixed. Positive values favor FP32.

The latest sweep is saved incrementally in IndexedDB when available. Restore
it in Sweeps after a reload and continue unfinished trials. Starting a new
sweep replaces the saved one. Recent individual runs are held in memory.
Export measurements to CSV and save the experiment or sweep JSON for reuse.
Share links contain the draft configuration in the URL fragment. Opening a
link loads the draft and waits for **Run training** to launch it.

## The size and precision study

| Preset | Runs | What varies |
| --- | ---: | --- |
| Quick | 24 | 3 widths × 4 learning rates × 2 seeds on moons |
| Pilot | 48 | 3 datasets × 2 widths × 2 depths × 2 rates × 2 formats |
| Full | 2,304 | 3 datasets × 4 widths × 2 depths × 6 rates × 2 momenta × 4 seeds × 2 formats |

All three presets train tanh MLPs with SGD for 250 updates on batches of 64.
Pilot and Full use moons, circles and spirals. Pilot uses widths 8 and 256,
depths 2 and 4, learning rates 0.001 and 1, zero momentum and training seed 1.
Data seed 17 fixes 512 training and 512 validation examples per task.
Full can take hours with curvature enabled. **Reuse completed runs** carries
matching trials forward from the current sweep. Turn off **Estimate curvature**
to prioritize throughput when comparing many runs.

The [pilot CSV](benchmarks/pilot.csv) contains final measurements from
Chrome 159 on Linux with WebGPU and an Intel Meteor Lake GPU. The model used
FP32 arithmetic in both arms. Only the storage of weights and biases changed.

| Learning rate | FP32 stalled updates | Simulated BF16 stalled updates |
| --- | ---: | ---: |
| 0.001 | 0.49% | 93.15% |
| 1 | 0.00075% | 44.27% |

Each cell is the median fraction at the last update across 12 runs. At the
lower learning rate, many proposed changes were too small to change a BF16
weight. Try the **Stalled updates** chart on a matched pair to see when that
starts. This pilot uses a single seed, so the full sweep is useful for
checking whether the pattern repeats.

The pilot allowed eight Lanczos iterations per probe. Only 19 of 48 final
estimates met the relative residual threshold of 0.0001. Check
`lanczos_residual` before interpreting `hessian_lambda_max`. For a closer
look, replay a run with a larger iteration budget in Advanced settings.

For batched GPU runs, `elapsed_ms` is the elapsed time for the group,
including diagnostics. Several rows share the same interval. Do not sum it
to estimate total wall time.

## What the charts measure

- Step 0 is the initialized model. At step `t`, training loss and L2 gradient
  norms use the minibatch at that step, before the next update. Each layer's
  norm includes its bias. The final point evaluates the model after all
  requested updates. Validation uses the held-out split.
- The Hessian chart estimates the **largest algebraic eigenvalue** of the
  mean training objective at stored weights. Rust computes Hessian-vector
  products by differentiating the reverse pass. Lanczos produces the estimate
  and a residual. Probes exclude optimizer rules and rounding and use a
  fixed prefix of the training set, or all examples with probe size 0.
  Connecting lines interpolate between measurements. Set the probe interval
  to 0 to disable them.
- **Stalled updates** is the fraction of nonzero proposed changes that left
  the stored weight unchanged on the preceding update.
- Full recording saves parameters and optimizer state every step, up to
  256 MB per run. Auto, Checkpoints and Replay trade storage for recomputation.
  Sweeps keep metric histories. The inspector recomputes intermediate tensors
  and adjoints from the nearest saved state in WASM. For WebGPU runs it labels
  the reconstruction and reports loss drift. Floating-point results can differ
  between devices, especially when replaying multiple steps.

## Supported experiments

[The registry](src/config.ts) defines the controls, defaults, validation rules,
data generation and sweep axes. Advanced settings and the JSON editor both
use that registry. The [graph compiler](src/graph.ts) checks shapes and
estimates memory before dispatch.

- **Data** includes moons, circles, spirals, XOR and a fixed nonlinear teacher.
  All tasks are two-dimensional binary classification. The 1D CNN and
  single-head transformer treat the two input coordinates as a short sequence.
- **Models** include linear, deep linear, MLP, residual, CNN, transformer
  and custom feedforward graphs. Use the operation builder or edit named
  expressions in **Advanced settings**. For example, try this shared branch.

  ```text
  h = tanh(dense(x, 32))
  out = dense(add(h, sin(h)), 1)
  ```

- **Learning** supports logit cross-entropy, mean squared probability error,
  SGD with momentum, AdamW, RMSProp, AdaGrad, and constant, linear or cosine
  learning rates. Custom loss expressions return a scalar per example, such
  as `square(add(sigmoid(out), neg(y)))`. A custom update like
  `lr * (g + decay * w)` specifies the amount subtracted from a weight.
  The parser accepts a limited math language and never executes JavaScript.
- **Precision** includes FP32 and an FP64 WASM reference. BF16, FP16,
  FP8 E4M3, FP8 E5M2 and INT8 simulate rounding with FP32 arithmetic.
  These settings measure numerical effects, with no native low-precision
  speedup implied. FP8 uses unit scale and saturation. INT8 uses a fixed
  range of ±1. Activation and backward-signal rounding can be set separately.
- **Execution** uses a [Rust autodiff engine](engine/src/graph.rs) compiled
  to WASM and [WebGPU kernels](src/train.wgsl) managed by a TypeScript
  worker. Auto favors WASM for tiny individual runs. It batches compatible
  dense models on WebGPU with FP32 or simulated BF16 weights, standard losses,
  SGD or AdamW and tanh, ReLU, sigmoid or identity activations. Other graphs,
  validation and curvature use WASM. Choose a specific device in Advanced
  settings to test a backend explicitly.

## Develop locally

Use Node.js 22.12 or newer, npm, a stable Rust toolchain with rustup, and a
modern browser with WebAssembly SIMD. WebGPU requires a compatible browser
and device on localhost or HTTPS.

```sh
rustup target add wasm32-unknown-unknown
npm ci
npm run dev
```

Open the printed URL ending in `/webrun/`. After Rust edits run `npm run wasm`.
The production build and preview use the same base path.

```sh
npm run build
npm run preview
```

## Verify and publish

`npm test` runs Rust numerical tests, builds the app and exercises the
production site with Playwright. Set `CHROME_BIN` to a Chrome or Chromium
executable if it is outside the detected locations. The suite compares
WebGPU against WASM when a GPU adapter is available.

```sh
npm test
# On a Linux machine with a Vulkan adapter, require the GPU checks
WEBRUN_VULKAN=1 npm test
# Optional one-step checks for all 2,304 configurations and two large models
WEBRUN_MATRIX=1 node tests/browser.mjs
# Optional 48-run pilot with full diagnostics, writing to a new CSV
WEBRUN_PILOT=pilot-local.csv node tests/browser.mjs
```

The site is built for `https://marbinner.github.io/webrun/`. In
[Settings → Pages](https://github.com/marbinner/webrun/settings/pages),
set the source to **Deploy from a branch**, choose **gh-pages** and
**/ (root)**, then save. For subsequent releases, push source changes to
`main` and run `npm run deploy`. This rebuilds the site and pushes the
contents of `dist/` to `gh-pages` while preserving the source checkout.
