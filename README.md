# Webrun

[Open Webrun](https://marbinner.github.io/webrun/) · [Numerical checks and benchmarks](docs/validation.md) · [Development guide](docs/development.md) · [Design plan](PLAN.md)

Webrun is a neural network playground for comparing short training runs and
inspecting the steps where they differ. Training, validation, curvature
estimation and visualization all run in your browser. The site serves static
files, including the fonts, worker and WebAssembly module.

![Six default panels for Two moons, including validation accuracy and the update condition number](docs/playground.png)

## Experiment presets

Choose a **Preset** in the Experiment pane or click its name in the
[preset library](docs/presets.png) to **start training immediately**.
The library includes 12 standard setups and 53 guided experiments. Each selection
starts one run. You can reopen earlier runs in History.

- Open the book beside the picker or **Presets** in the top bar to search
  by topic, dataset, model or optimizer. Use the **eye icon** to preview
  the training points, starting settings and what to inspect.
- From a preview, **Run preset** starts training. **Load settings** opens
  an editable draft. Previews stay available while a job is running.
- **Preview sweep** opens an editable comparison in Sweeps. Check the axes
  and run count before starting. **Show last sweep** returns to the previous
  results until you start a new sweep.

Changing individual settings edits the draft. Choose one of the five
synthetic thumbnails or the three image datasets below them. The links
beside each section open its detailed settings.
**Revert** restores the current run's settings. **Reset** loads the default
**Two moons · MLP** draft. Click **Run training** to apply your edits.

| Topic | Try this first | What to look for |
| --- | --- | --- |
| Standard | XOR · Tiny MLP | Inspect four tanh activations, then vary the width across two seeds. |
| Image classification | MNIST · Image classifier | Inspect a held-out digit at initialization and after training. |
| Edge of stability | Progressive sharpening | Jump from the first ratio above one to the first 10% rise and the largest jump. |
| Spike timing | CIFAR-10 · Move one parameter | Open Timing lab and test shifts of two and four steps. Compare with a matched control. |
| Optimization | Momentum and overshoot | Compare the training loss at different momentum settings. |
| Signal flow | Two paths, one gradient | In Graph, check that the two contributions at `h` sum to the gradient at the same index. |
| Architectures | Attention in two dimensions | Inspect the two rows of attention probabilities for one example. |
| Generalization | Memorizing noisy moons | Find the lowest validation loss, then compare the decision boundary with the final step. |
| Precision | Lost updates in BF16 | Compare the fraction of unchanged weights across rounding policies and learning rates. |

### Explore Gaussian Dip

[Open the Gaussian Dip showcase](https://marbinner.github.io/webrun/#gaussian-dip)
or select **Gaussian Dip · Spirals** under **Signal flow**. The preset trains
a 12-layer MLP on two noisy spirals. Drag **Preview depth** to compare the
scaled and fixed curves without retraining. Point at either plot to read
the output and slope at the same input. To train at another depth, edit
**Hidden layers** and choose **Run training**.

![Gaussian Dip on Spirals with linked activation plots, decision boundary and training metrics](docs/gaussian-dip.png)

**Gaussian Dip** uses the numerical depth rule from *A depth-scaled Gaussian
Dip* (pp. 1 and 3). For `L` hidden activations, all layers share one set of
[coefficients](src/gaussianDip.ts). The output layer stays linear.

$$
\phi_L(x) = a x + c - b e^{-x^2/2}, \qquad
\phi_L'(x) = a + b x e^{-x^2/2}
$$

Here $a=\sqrt{1-\alpha}$, $b=3^{3/4}\sqrt{\alpha}$ and
$c=(3^{3/4}/\sqrt{2}-\sqrt{3\sqrt{3}/2-2})\sqrt{\alpha}$.
**Fixed Dip** keeps $\alpha=1/4$. The curves coincide through six hidden
layers. At 32 layers the scaled slope ranges from 0.646 to 1.297, compared
with 0.175 to 1.557 for the fixed curve. In a custom graph use
`gaussian_dip(h)` or `fixed_dip(h)`. Depth follows the longest path of
hidden activations to the logits.

**Preview sweep** compares both variants at 4, 12 and 32 layers with seeds
7 and 11. Each pair starts from identical weights and batches. The preset
uses width 48, fan-in normal weights, zero biases, AdamW with zero decay,
learning rate 0.001 and 200 batches of 64 (25 epochs). This is a Webrun
experiment using its own Spirals split. All 12 trials use WASM to keep
arithmetic consistent across depths. Both variants also support WebGPU.

### Try Rational Bend and Damped Bend

[Train Rational Bend](https://marbinner.github.io/webrun/#rational-bend)
on a 12-layer MLP or [try Damped Bend](https://marbinner.github.io/webrun/#damped-bend)
at 32 layers. Both functions combine a centered quadratic with a correction
that reduces the slope in the tails. Damped Bend applies stronger damping.

![Spread of signals across random networks, training metrics and update diagnostics for Damped Bend](docs/damped-bend.png)

- **Shape** shows the activation and its local derivative.
- **Signal** estimates mean square and gradient gain through Gaussian layers.
- **Spread** uses the same random draws for 512 simulated width-48 networks
  per curve. Compare the median mean square and the gap between the 90th and
  10th percentiles. Look at both plots together. Signals that shrink to zero
  can also have a small spread.

These are initialization previews. The training panels below use the selected
run. **Preview sweep** compares the two bends with Moment Balance, Centered
Huber, Centered Dip and Gaussian Dip at 12 and 32 layers with seeds 7 and 11.
All 24 runs use the Gaussian Dip preset's training settings. Both bends
also work in RNNs and custom graphs as `rational_bend(h)` and
`damped_bend(h)`. See [the derivation](docs/activations.md#rational-bend-and-damped-bend).

### Compare Moment Balance, Centered Huber and Centered Dip

Start with [Moment Balance](https://marbinner.github.io/webrun/#moment-balance),
[Centered Huber](https://marbinner.github.io/webrun/#centered-huber) or
[Centered Dip](https://marbinner.github.io/webrun/#centered-dip). Each trains
a 12-layer MLP on Spirals. **Shape** compares outputs and derivatives at the
same input. **Signal** follows mean square and the product of mean squared
slopes through idealized layers with Gaussian mixing. Change **Initial mean
square** from 2 to 1 to see where the four curves agree on signal size.
Preview controls leave the trained model and its measurements unchanged.

![Moment Balance and Centered Huber compared at 12 layers, with the Spirals training run below](docs/moment-balance.png)

**Preview sweep** trains all three activations and Gaussian Dip at 12 and 32
layers with seeds 7 and 11. These 16 runs use the same training settings as
the Gaussian Dip preset above. For a custom graph use `moment_balance(h)`,
`centered_huber(h)` or `centered_dip(h)`. All three also work in recurrent
layers. The depth rule counts stacked layers, so unrolling an RNN for more
time steps leaves its coefficients unchanged.

[How the activations work](docs/activations.md) · [Coefficients and preview calculations](src/activationProfiles.ts)

### Explore Band 0.75

[Train a row-by-row RNN on MNIST](https://marbinner.github.io/webrun/#band-rnn)
or [train an MLP on Spirals](https://marbinner.github.io/webrun/#band-mlp).
Both presets are under **Signal flow**. Choose **Shape** to compare the output
and slope with tanh. Drag the input across either end of the linear interval.
Choose **Memory** to trace one value through 100 applications of each activation.

![Band and tanh over 100 steps alongside MNIST predictions and RNN training metrics](docs/band-rnn.png)

The activation in *A linear interval for recurrent memory* (pp. 1–2) sets
$c=\operatorname{clip}(x,-0.75,0.75)$ and $r=x-c$. Its value and slope are

$$
f(x)=c+\frac{r}{\sqrt{1+16r^2}},\qquad f'(x)=(1+16r^2)^{-3/2}.
$$

Inside the interval the output equals the input and the slope is 1. The
[scalar example](src/band.ts) uses unit weight, zero bias and no new input.
Starting at 0.50, Band keeps the value at 0.50 and the sensitivity at 1.
After 100 steps tanh reaches 0.1187 and its sensitivity falls to 0.0131.

The trained RNN starts each sequence at zero. Each layer computes
$h_t=f(x_t W+h_{t-1}R+b)$ with shared parameters. The recurrent matrix
starts orthogonal with seeded row signs on a cosine basis. Updates are
unconstrained, so the scalar example gives no guarantee about learned memory.
The last hidden state feeds a linear readout. In **Graph**, inspect `R1`
or the hidden states at individual steps. Use `band(h)` in a custom graph.

**Preview sweep** compares Band with tanh using seeds 7 and 11. The RNN
sweep varies MNIST resolution (7 or 14 rows). The MLP sweep varies depth
(2 or 4 hidden layers). Both use 32 hidden units per layer, 512 training
examples, 200 AdamW updates and a batch size of 32. These Webrun exercises
use the site's data splits. The RNN uses WASM. Dense Band MLPs also support
WebGPU training and curvature probes.

### Explore the edge and predict a spike

Press **P** and choose a topic. The [stability walkthrough](docs/stability.md)
covers 14 **Edge of stability** studies and 9 **Spike timing** experiments.
Try the learning-rate slider in **Explore**, then fork the run. In
**Timing lab**, compare forecasts with the first 10% rise above the
running minimum. Edit one parameter, vary the noise and rescore the
same branches at different thresholds.

### Keyboard shortcuts

Press **?** to see the [shortcut guide](docs/keyboard.png). Press **Esc**
to leave an editor before using shortcuts. Moving the cursor pauses replay.

| Keys | Action |
| --- | --- |
| ← / →, Shift + ← / →, PgUp / PgDn | Move one, ten or one hundred steps |
| Home / End, G | First step, latest step or exact step |
| J / K / L, Space, − / + | Reverse, pause, forward, toggle playback, change speed |
| ↑ / ↓ | Previous or next tensor in Graph |
| 1–6 | Playground, Sweeps, Graph, Metrics, Performance, History |
| P / S / R / C | Presets, setup, switch run, compare |
| F / T, Ctrl or ⌘ + Enter | Fork, train more, run or pause training |

## Try an experiment

1. **Playground** opens with a 300-step MLP on two moons. Drag across a plot
   to see the decision boundary at the same step. The arrow keys move one
   step at a time. Click the step number to jump to an exact step. Press
   Enter to go there or Escape to cancel. Use **Fork** to try a different
   learning rate with the same parameters and optimizer state.
2. [Sweeps](docs/sweeps.png) opens with a 24-run comparison of learning rates, widths and
   seeds. The preview shows how many trials each cell covers. Start **Quick**,
   click a heatmap cell and compare the trajectories. Use **Trial order** to
   sort by validation loss or accuracy.
   Choose **Open** on a saved trial or **Replay** on a metrics-only trial.
3. Read [Graph](docs/graph.png) from top to bottom. Colors and symbols
   identify tensor roles. Parameters enter from the left and dashed lines
   show connections that skip rows. Switch **Tensors** to **Layers** to see
   each dense layer's output. Use **Inputs** and **Used by** to follow a
   connection in either direction. Each node shows the RMS of its values (v)
   and loss gradients (∇). Select a tensor and click either heatmap to see the
   same entry in both. The maps scale independently. Green is positive and
   purple is negative. Hover over either reading for full precision or choose
   **Raw values** for a table. The underlined signal controls tracking,
   pinning and statistics. Shared tensors also list each incoming gradient
   contribution in the signal menu.
4. To compare storage precision, choose **Pilot** in Sweeps. Select **Paired
   Δ loss** for the difference in validation loss between simulated BF16 and
   FP32 with every other setting held fixed. Positive values favor FP32.
5. In **Graph**, choose **Track entry**, **Track norm** or **Distribution**.
   [Metrics](docs/metrics.png) plots these observables over time. Choose **Add
   metric** for custom formulas, then compare two runs by overlay or difference.
6. [Performance](docs/performance.png) breaks down the time spent on training,
   validation, recording and curvature. Benchmark the draft or a preset with
   probes on and off, without adding runs to History.
7. [History](docs/history.png) highlights the current run. Search recent runs by preset,
   dataset, model, optimizer, precision or seed, then sort by accuracy or
   validation loss. The run selector and **Compare** offer the same tools
   when there are multiple choices.

## Inspect, arrange and continue a run

Open **Σ Run setup** from any tab. The [mathematical view](docs/setup.png)
separates the active run, its comparison and the draft. Expand the model for
every tensor equation and shape. On desktop, **Pin setup** replaces the controls
with a [live reference beside the charts](docs/pinned.png). The pin icon restores the controls.
In Sweeps, each row has its own Σ button. Export the setup to get a versioned
`webrun.training/v1` JSON description of every phase. Update intervals include
the start step and exclude the stop step. This record contains the configuration
and backend for each interval. The experiment editor and share links use a
single draft configuration.

Choose **[Panels](docs/panels.png)** in the Playground run bar to customize
the dashboard. The opening run offers 58 panels and starts with six visible.
Search by name, browse a category, or use **Selected** to remove panels.
Choose **Apply** to save on this device or press Escape to discard changes.
**Restore defaults** resets the selection when you apply it. Your panel order,
sizes and folds are stored separately.

The default set shows the decision boundary or validation images, loss,
gradient norm, validation accuracy, Hessian eigenvalue and condition number.
With curvature recording off, parameter norm takes the eigenvalue's place.
Activation and stability experiments add their own views. You can hide
these in **Panels** too. Try grouping panels by the question you want to answer.

- **Validation gap**, **Best validation loss** and **Loss trend** to see
  when batch loss keeps improving after held-out performance levels off.
- **Layer imbalance**, **Gradient flow** and **Largest layer share** to see
  where gradients concentrate. The layer norms include biases and depend on
  layer size.
- **Stalled updates**, **Sub-ULP proposals** and **Storage discrepancy** to
  investigate whether small proposed changes survive storage rounding.

**Compact** is the default for new layouts. At 1280 × 720 the Playground
fits nine single panels with the standard sidebar. Toggle **Compact** next
to **Train more** to switch density. Playground and Metrics share this
preference and keep separate layouts. Use the sidebar icon by **Experiment**
to make room for more charts or a wider graph. Select **Experiment** in
the run bar to bring it back. On a phone, that button opens the controls.

Hover over a panel or focus its controls to reveal the drag grip and
resize button. Touch screens show both directly. The [grid icon](docs/compact.png)
next to the fullscreen arrows sets one panel's size in columns × rows.
Choose 2 × 2 or 3 × 2 to give a chart more
space, or 1 × 1 to shrink it. The picker supports up to 4 × 3. A wide panel
fits the available columns and regains its saved width when space returns.
A single pinned metric fills up to four columns and two rows unless you
have already saved a size.

Drag the grip on a chart, or focus it and use the arrow keys to reorder.
The chevron folds a panel and the diagonal arrows enlarge it. **Reset layout** is below the charts.
Playground and Metrics layouts and pinned formulas persist on this device.

**Train more** adds updates to the selected run from its final checkpoint, even
when the timeline is showing an earlier point. Weights, optimizer buffers,
master weights, batch position and stochastic rounding continue on the same
backend. The step cap is 10,000. Added steps use a constant rate that defaults
to the last applied value, subject to the supported minimum of 1e-8. Edit the
rate in the dialog if needed. Past schedules are preserved. **Stop** on an
individual run finishes the current chunk and saves a resumable checkpoint.
Use **Fork** to branch from a different point.

When IndexedDB is available, **History → Restore last run** opens the latest
user-trained run with its measurements and phase checkpoints after a reload.
The automatic opening demo leaves that save intact. Other recent runs stay in
memory. The last sweep is saved separately and incrementally. Starting a new
sweep replaces the saved one. Sweeps retain initial and final checkpoints when
their combined size fits 64 MB. Larger sweeps save measurements and offer
replay for inspection. Restore the sweep to continue unfinished trials.
Export measurements before clearing browser storage.

## Inspect weight updates

In Playground, use **Panels** to add matrix diagnostics side by side.
Choose a matrix such as **W2** or **R1** on any of them. The selection
applies to all matrix diagnostics. At step t the panels
measure the stored change ΔW from t−1 to t and the raw gradient ∇W evaluated
at t−1. Step zero has no preceding update. **Compare** overlays the same matrix
name in both runs. For charts that pair ΔW and ∇W, comparison plots ΔW
from each run.

- **Condition number** plots σmax / σmin on a log scale. Near 1 means
  similar scaling in all directions. A triangle at the top marks ∞ for a
  nonzero rank-deficient matrix. This measures each matrix, independently
  of the conditioning of the loss Hessian.
- **Stable rank** measures how many directions carry substantial energy,
  using the squared Frobenius norm divided by σmax². **Effective rank** uses
  the exponential of the entropy of normalized singular values.
  **Numerical rank** counts singular values above σmax times the larger matrix
  dimension times FP64 epsilon. The same cutoff detects rank deficiency.
  A zero matrix has numerical rank zero. Its condition number, stable rank
  and effective rank are undefined.
- **Descent alignment** is the cosine between ΔW and −∇W. Pair it with
  **Relative step** (‖ΔW‖ / ‖W‖ before the update), **Update norm** or
  **Update density** (fraction of entries changed in storage).

An independent worker samples completed or stopped runs, including their first
and last updates. Sampling is sparser for large matrices. Consecutive saved
states give exact changes. Gradients and missing steps are replayed in WASM,
so GPU results may differ. The spectrum uses a bounded FP64 Jacobi SVD.
The short side must be at most 256 and its square times the longer side at
most 20 million. Small singular values can be dominated by rounding in
low-precision inputs.

## Custom observables

Formulas use a bounded expression parser. Tensor IDs match Graph. Entries and
input slots are zero-based. Evaluation uses an independent WASM worker after
training completes or stops. Choose the sampling interval in Metrics.

| Formula | Measurement |
| --- | --- |
| `norm(grad(W1)) / norm(W1)` | Relative gradient for the first weight matrix |
| `cosine(grad(W1), momentum(W1))` | Gradient alignment with stored momentum |
| `distribution(grad(T6))` | 10th, 50th and 90th percentiles, or medians for comparison |
| `norm(samplegrad(W1, 0))` | First example's gradient before batch averaging |
| `condition_number(grad(W1))` | Raw gradient condition number |
| `condition_number(stored_update(W1))` | Condition number of the next stored update |
| `stable_rank(update(W1))` | Stable rank of the proposed update |
| `effective_rank(stored_update(W1))` | Entropy-based rank of the stored update |
| `numerical_rank(stored_update(W1))` | Numerical rank after storage rounding |
| `-cosine(grad(W1), stored_update(W1))` | Alignment of the next update with steepest descent |
| `max(singular_values(W1))` | Largest singular value for a small matrix |
| `fraction(abs(update(W1)) < ulp(W1))` | Fraction of proposals below one unit of storage precision |
| `at(stored_update(W1), 0)` | First coordinate's change after rounding |

Update formulas preview one update at the selected state, including at the
endpoint. Singular values use a bounded Jacobi iteration on small matrices.
The formula reference in the editor lists available operations and inputs.

## The size and precision study

| Preset | Runs | What varies |
| --- | ---: | --- |
| Quick | 24 | 3 widths × 4 learning rates × 2 seeds on moons |
| Compare precision | 40 | 2 widths × 2 rates × 2 seeds × 5 storage profiles on moons |
| Pilot | 48 | 3 datasets × 2 widths × 2 depths × 2 rates × 2 formats |
| Full | 2,304 | 3 datasets × 4 widths × 2 depths × 6 rates × 2 momenta × 4 seeds × 2 formats |

All four presets train tanh MLPs with SGD for 250 updates on batches of 64.
Pilot and Full use moons, circles and spirals. Pilot uses widths 8 and 256,
depths 2 and 4, learning rates 0.001 and 1, zero momentum and training seed 1.
Data seed 17 fixes 512 training and 512 validation examples per task.
Full can take hours with curvature enabled. **Reuse completed runs** carries
matching trials forward from the current sweep. Turn off **Estimate curvature**
to prioritize throughput when comparing many runs.

See the [40-run precision study](docs/validation.md#weight-storage-experiment)
for the effect of FP32 master weights and stochastic rounding.

The [original pilot CSV](benchmarks/pilot.csv) contains measurements from
Chrome 159 on Linux with WebGPU and an Intel Meteor Lake GPU before GPU
curvature was added. The model used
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
  mean training objective at stored weights. Rust or WebGPU computes
  Hessian-vector products by differentiating the reverse pass. Lanczos
  produces a small tridiagonal matrix. WASM computes the largest Ritz
  value and its residual. Probes exclude optimizer rules and rounding and use a
  fixed prefix of the training set, or all examples with probe size 0.
  Connecting lines interpolate between measurements. Set the probe interval
  to 0 to disable them.
- **Stalled updates** is the fraction of nonzero proposed changes that left
  the stored weight unchanged on the preceding update.
- Full recording saves parameters and optimizer state every step, up to
  256 MB per run. Auto, Checkpoints and Replay trade storage for recomputation.
  The inspector recomputes intermediate tensors
  and adjoints from the nearest saved state in WASM. For WebGPU runs it labels
  the reconstruction and reports loss drift. Floating-point results can differ
  between devices, especially when replaying multiple steps.

## Supported experiments

[The registry](src/config.ts) defines the controls, defaults, validation rules,
data generation and sweep axes. Advanced settings and the JSON editor both
use that registry. The [graph compiler](src/graph.ts) checks shapes and
estimates memory before dispatch.

- **Data** includes moons, circles, spirals, XOR and a fixed nonlinear teacher.
  The [image datasets](docs/datasets.md) add ten-class CIFAR-10, MNIST
  and Fashion-MNIST from real training subsets, with native, half or
  quarter resolution. The RNN, 1D CNN and single-head transformer use either
  two coordinate tokens or one token per image row.
- **Models** include linear, deep linear, MLP, residual, CNN, RNN, transformer
  and custom feedforward graphs. Use the operation builder or edit named
  expressions in **Advanced settings**. For example, try this shared branch.

  ```text
  h = tanh(dense(x, 32))
  out = dense(add(h, sin(h)), 1)
  ```

- **Learning** supports logit cross-entropy, mean squared probability error,
  centered half-squared error on image logits, SGD with momentum, AdamW,
  RMSProp, AdaGrad, and constant, linear or cosine
  learning rates. Custom loss expressions return a scalar per example, such
  as `square(add(sigmoid(out), neg(y)))`. A custom update like
  `lr * (g + decay * w)` specifies the amount subtracted from a weight.
  The parser accepts a limited math language and never executes JavaScript.
- **Precision** includes FP32 and an FP64 WASM reference. BF16, FP16,
  FP8 E4M3, FP8 E5M2 and INT8 simulate rounding with FP32 arithmetic.
  These settings measure numerical effects, with no native low-precision
  speedup implied. FP8 uses unit scale and saturation. INT8 uses a fixed
  range of ±1. Optional FP32 master weights accumulate updates for BF16,
  FP16 and both FP8 formats. Stochastic BF16 uses a reproducible random
  stream indexed by seed, step and parameter coordinate after initialization.
  Activation and backward-signal rounding can be set separately.
- **Execution** uses a [Rust autodiff engine](engine/src/graph.rs) compiled
  to WASM and [WebGPU kernels](src/train.wgsl) managed by a TypeScript
  worker. Auto uses WASM for tiny individual runs. It times disposable
  warm steps for eligible batches and models within a calibration budget.
  CPU sweeps use up to four workers. GPU sweeps batch up to 32 compatible
  dense models with FP32 or any BF16 weight profile, standard losses, SGD
  or AdamW and tanh, ReLU, sigmoid, Gaussian Dip, Fixed Dip, Band 0.75,
  Centered Huber, Centered Dip, Moment Balance, Rational Bend, Damped Bend or
  identity activations. Eligible probes
  use the GPU. Timing monitors, GELU, validation, image and FP64 probes
  and probes exceeding the GPU workspace budget use WASM. Select a device in Advanced settings
  to test a backend explicitly.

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

`npm run check` checks formatting, TypeScript and Rust lint rules.
`npm test` covers run history, sweep planning and the Rust engine. It also
builds the app, compares WASM results with PyTorch fixtures and exercises
the production site with Playwright.
See [validation notes](docs/validation.md) for tolerances, a known FP32
RMSProp phase difference and reproducible benchmarks. Set `CHROME_BIN` to a Chrome or Chromium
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
