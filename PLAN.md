# Webrun design plan

**Status** — The core includes browser training, sweeps, checkpoint
continuation, a mathematical run reference, configurable panels, tensor
observables, mixed weight storage and WebGPU curvature probes. The
[validation notes](docs/validation.md) track reference checks, limitations
and performance experiments. See the [README](README.md) for
current capabilities and limitations. This document records the longer-term
design, including proposed scheduling policies, benchmarks and milestones.

## What Webrun should make easy

Train neural networks entirely in the browser to build intuition about deep
learning theory. The first priority is comparing many short runs across
hyperparameters and seeds. From any surprising result, a user should be able to
follow the evidence down to a particular step, example, tensor and gradient.

## Decisions from the design discussion

- Optimize across all three scales, from thousands of tiny networks to a few
  models with millions of parameters. Measure performance separately at each scale.
- Build our own automatic differentiation engine in Rust. Use WebAssembly
  for local CPU execution and WebGPU for GPU acceleration.
- Let users define arbitrary computation graphs, objectives and optimizers
  through a visual editor, declarative configs and mathematical expressions.
  All three should describe the same experiment.
- Support full inspection of values and gradients. When resources are tight,
  make the tradeoffs between recording, sampling and replay visible.
- Treat numerical precision as an experiment variable. Include mixed precision,
  configurable measurement precision and a numerical reference mode.
- Cover linear and deep linear networks, MLPs with optional residual paths,
  general feedforward DAGs, CNNs and transformers. Support teacher–student
  experiments with independently configured teacher and student models.
- Build a responsive scientific IDE. Keep the default workspace quiet and
  reveal extra controls, plots and inspectors on demand.

## First experiment — size, optimizer settings and precision

**How do width and depth change the range of learning rates that train
reliably, and does the answer change across datasets or numerical formats?**

Use three locally generated binary classification tasks so the same model,
objective and plots work across datasets. Hold each dataset and split fixed.
Use two inputs, equal-width tanh hidden layers with biases, and one output
logit. Keep the number of updates and examples seen equal. Report parameter
count and elapsed time separately so users can also compare computational cost.

| Axis | Proposed values |
| --- | --- |
| Dataset | Two moons, concentric circles, two spirals |
| Hidden width | 8, 32, 128, 256 |
| Hidden layers | 2, 4 |
| Learning rate | Six logarithmically spaced values from 0.001 to 1 |
| SGD momentum | 0, 0.9 |
| Training seed | 1, 2, 3, 4 |
| Precision | FP32 baseline and simulated BF16 weight storage |

This gives **1,152 configurations per precision, or 2,304 runs in 1,152
matched pairs**. Determine concurrency from the device and the memory cost of
each group. Start with 48 runs covering all three datasets, both precisions,
the narrowest and widest models, both depths and both endpoint learning rates.
Use seed 1 and zero momentum for this pilot. Reuse completed runs as the full
matrix fills in. Allow pause, resume and cancellation.

1. Show a width-by-learning-rate heatmap per dataset, with controls for depth,
   momentum and precision. Start with median final validation loss. Show
   individual seeds, spread, completed counts and failures alongside it.
2. Select a cell to compare trajectories for matched seeds and see the
   within-pair change in validation loss. Report incomplete and failed pairs
   separately. Count numerical failures such as nonfinite loss or weights
   among attempted runs. Track device errors and cancellations separately.
3. Scrub to a loss spike. Inspect curvature, layer gradients and the network
   graph at that step. Select a tensor to see its values and backward signal.
4. Fork from an earlier checkpoint, change one setting and compare the resulting
   trajectories while keeping the original run intact.

## One source of truth for experiments

Keep three distinct representations.

| Representation | Responsibility |
| --- | --- |
| Experiment space | A versioned registry of available components, typed fields, defaults, bounds, dependencies, compatibility checks and suggested sweep ranges. |
| Experiment config | A user's choices, including fixed values, sweep axes, seeds, metrics and recording policy. |
| Resolved run | One immutable combination with defaults filled in, identified data, explicit random streams and a stable ID. Record the actual backend, precision and engine version alongside the result. |

Generate the editor, validation and TypeScript types from the same definitions.
Allow any eligible field to become a sweep axis. Preview run count and estimated
memory before launch. Reject invalid combinations with a reason. Support
exporting and sharing a versioned config independently of large data or traces.

The proposed first sweep could be expressed as follows.

```yaml
dataset: { train: 512, validation: 512, data_seed: 17 }
model: { kind: mlp, activation: tanh, init: xavier_uniform, bias: true }
objective: { kind: binary_cross_entropy_with_logits, reduction: mean }
optimizer: { kind: sgd }
training: { steps: 250, batch: 64 }
sweep:
  dataset.kind: [two_moons, concentric_circles, two_spirals]
  model.width: [8, 32, 128, 256]
  model.hidden_layers: [2, 4]
  optimizer.lr: { scale: log, min: 0.001, max: 1.0, count: 6 }
  optimizer.momentum: [0, 0.9]
  seed: [1, 2, 3, 4]
  precision.profile: [fp32, simulated_bf16_weights]
observe:
  loss: { every: 1 }
  validation_loss: { every: 25 }
  gradient_norm: { every: 1, groups: [global, layer] }
  hessian_max: { every: 50, data: full_train, method: lanczos, precision: fp32 }
```

Derive separate random streams for initialization, data, minibatches, stochastic
layers, rounding and probes. For each shape, start the precision pair from the
same unrounded weights, with identical examples in the same order. Across
widths, match the data stream and initialization rule. Reordering a sweep,
changing the number of runs in a batch or enabling a probe should leave the
random draws for each run unchanged.

## Precision is part of the experiment

Give each profile explicit formats for stored parameters, forward and backward
operands, accumulation, gradients, optimizer state, master weights and probes.
Record rounding points, rounding rule, overflow behavior, scaling and the
actual execution path. Show these details in the inspector. Never substitute
an available format silently.

| Format | Planned browser execution |
| --- | --- |
| FP32 | WebGPU and WASM baseline |
| FP64 | WASM CPU training and reference measurements |
| FP16 | WebGPU when the device exposes `shader-f16`, with a separately labeled simulation option |
| BF16 | Explicit rounding at selected boundaries with wider arithmetic |
| FP8 | Separate E4M3FN and E5M2 simulations with explicit scaling and saturation policies |
| INT8 | Separate quantization experiment with defined scales, zero points and gradient rule |

These choices follow the [WGSL floating-point types](https://www.w3.org/TR/WGSL/#floating-point-types),
the [WebGPU FP16 feature](https://www.w3.org/TR/webgpu/#shader-f16),
[WebAssembly number types](https://webassembly.github.io/spec/core/syntax/types.html#number-types)
and the [FP8 format definitions](https://onnx.ai/onnx/technical/float8.html).
Keep simulated results separate from measurements of native hardware throughput.

For the first precision comparison, round all trainable parameters to BF16
at initialization and after each update using round-to-nearest, ties-to-even.
Use the rounded values in FP32 arithmetic. Keep gradients, momentum, updates
before storage and probes in FP32. Neither profile keeps a separate master
copy. Track the fraction of nonzero proposed updates that leave the stored
value unchanged. This directly tests whether small updates disappear.

Compute curvature on the smooth FP32 training objective at the stored parameter
values, outside the rounding operation. Label the probe precision and dataset.
Later comparisons can vary activation precision, accumulation, master copies
and loss scaling independently. Use FP64 reference runs for short numerical
checks and test rounding at ties, subnormal values and overflow boundaries.

## The graph is the shared mathematical representation

Represent a single step as a directed acyclic graph of immutable tensor values.
Operations consume and produce values. Give tensors stable logical IDs, named
axes, shapes, data types and module paths. Explicit state inputs and outputs
connect successive steps. A shared parameter has one identity across its uses.

The graph viewer should support three levels of detail.

- Collapse layers and modules, including residual blocks and attention.
- Expand to contractions, broadcasting, nonlinearities, normalization and
  reductions. Show shapes and incoming dependencies.
- Inspect individual entries, sample slices and the scalar terms of a selected
  operation on demand. Avoid constructing an entire scalar graph up front.

For each differentiable tensor `x`, expose its forward value and the adjoint
`dL/dx` for the selected scalar objective. At fan-out points, show each
downstream use's contribution as well as their sum. For a residual block this
lets the user compare the skip path and the learned path. Distinguish a zero
gradient from a disconnected, undefined or unrecorded gradient.

Keep the **logical graph** available after compilation. The **execution graph**
can fuse operations, eliminate unused work and reuse buffers. Preserve a mapping
between them so requesting a hidden intermediate can trigger a capture or a
replay with that value exposed.

### Differentiation and measurement

Define reverse and forward differentiation rules using graph primitives. Build
gradient graphs with reverse mode and Hessian-vector products by applying
forward mode to the gradient graph. Reuse the same operations for user-defined
observables. Specialized kernels must preserve these semantics.

Define step `t` as the state after `t` completed updates. Report loss, activations,
raw gradients and curvature at those parameters. Label the batch and reduction.
Expose clipping, momentum, preconditioning, weight decay and the actual update
to step `t + 1` separately. Keep per-example gradients distinct from slices
of a batch gradient.

| Signal | Proposed initial collection policy |
| --- | --- |
| Training loss, global and layer gradient norms | Every step, visible by default |
| Validation loss, accuracy where applicable, weight and update norms, distance from initialization | At configurable intervals |
| Largest algebraic Hessian eigenvalue | Visible by default, sampled every 50 steps initially and on demand |
| Per-node activation and gradient summaries | Configurable mean, RMS, spread, extrema and sparsity |
| Full tensors, histograms, spectra and edge contributions | Selected recordings or on-demand inspection |

For curvature, use matrix-free Lanczos with a convergence check. Show the
measurement step, data subset, objective, iteration count and residual. Mark
estimates that have not converged. Test against dense eigendecomposition on
tiny networks, including a case with a dominant negative eigenvalue. For
plain full-batch gradient descent, offer the [edge of stability](https://arxiv.org/abs/2103.00065)
reference `2 / learning_rate`. Keep its optimizer assumptions visible.

### History and observability

Treat history conceptually as `[run, step, ...tensor axes]`. Give the user
three ways to obtain a value.

1. **Continuous summaries.** Keep compact metric series. Share reductions such
   as the per-layer sums of squared gradients needed for the global norm.
2. **Exact recording.** Pin tensors, entries, example slices or steps. Allow
   full recording for runs that fit the budget. Report estimated bytes before
   training and preserve recorded precision.
3. **Checkpoint and replay.** Save parameters, optimizer and model state,
   scheduler position, data sampler and random streams. Restore the nearest
   checkpoint and replay with the requested probes. Cache nearby inspected steps.

Label data as recorded, replayed, estimated or unavailable. A single FP32
activation of shape `[128, 64]` and its gradient use 31.25 GiB across 512 runs
and 1,000 steps. Exact historical inspection requires budgeting for recordings.
Check replay against saved measurements and surface any drift. Avoid promising
bitwise replay across devices, backends or changes to kernel fusion.

Estimate the size of full traces, pinned tensors and summaries before launch.
If full history exceeds the budget, first reduce concurrent runs where that
helps. Offer narrower captures, less frequent measurements or replay for the
remaining gap. Show the effective policy and any omissions in each result.
Preserve explicitly pinned values or flag that the request cannot fit.

## Proposed implementation

- **TypeScript UI** for the config editor, linked charts, DAG and tensor inspector.
- **Rust compiled to WebAssembly in a worker** for the registry, graph, custom
  autodiff, sweep scheduling, memory planning and CPU execution. Keep the core
  runnable natively for development tests.
- **WebGPU via wgpu and WGSL** for accelerated execution. Provide a WASM CPU
  path for devices without WebGPU and for workloads where it wins. Keep all
  training, analysis and persistence local to the browser.

Compile once per compatible group of runs. Group by operations, tensor shapes,
precision and required instrumentation. Pass varying rates and other scalar
hyperparameters as data. Cache pipelines and reuse allocated buffers. Model
the run axis separately from the example axis so gradients, optimizer state,
randomness and reductions stay independent.

Batch compatible runs within the measured memory budget. Share common inputs,
keep training state on the device, submit bounded chunks of steps and read
compact results back asynchronously. Schedule rendering independently. Keep
pause, cancellation and single-step inspection responsive.

### Performance across scales

Use three benchmark groups to guide optimization. The ranges are workload
targets. The scheduler should adapt to device limits and measured performance.

| Model parameters | Workload | Optimize and measure |
| --- | --- | --- |
| Roughly 100–10,000 | Thousands of short runs | Completed runs per second, dispatch cost and startup latency |
| 10,000–1 million | Dozens to hundreds of runs | Throughput across compatible runs and peak memory |
| 1–10 million | One or a few runs | Step latency, memory headroom and inspection responsiveness |

The first sweep covers the smaller two groups. For the third, benchmark two
additional MLPs with two equal-width hidden layers each. Widths of 1,024
and 3,072 give about 1.05 million and 9.45 million parameters respectively.

Benchmark end-to-end sweep time, time to first plot, peak memory, responsiveness
and measurement overhead. Compare cold and warm execution, with and without
curvature probes. Use those results to choose backend and batch size. Explore
fused updates, specialized matrix kernels and multiple steps per workgroup for
tiny models after the general path is correct.

## Interaction design

Open on a compact experiment editor and a results area. Keep run controls,
progress, the active comparison and selected metrics immediately accessible.
Let users open and pin panels for the graph, tensor details, advanced numerical
settings or profiling. Preserve their layout and selection between views.
Measure time to first result, input latency during training and scrub latency
on both recorded and replayed steps. Prioritize the selected run for inspection.

Use one selection across all views, including run, step, phase, tensor and
example. Keep the config editor, main workspace, timeline and inspector linked.

- **Sweep view** — Heatmaps with selectable axes, individual seeds, aggregate
  curves, spread and explicit failures. Compare paired seeds and show how many
  runs contributed to each summary.
- **Run view** — Overlay trajectories, align cursors, pause, scrub, step through
  forward and backward operations, and fork from a checkpoint.
- **Graph view** — Pan, zoom and expand modules. Color by activation or gradient
  RMS, change from initialization, or a difference between runs. Keep scales
  consistent when comparing layers.
- **Tensor inspector** — Show forward and backward heatmaps, histograms, raw
  entries, slices and histories. Pin measurements directly from a node.

## Proposed build order and checks

1. **Reference engine.** Build the typed config, custom Rust autodiff and CPU
   graph. Cover MLPs, MSE, stable binary cross-entropy with logits and SGD with
   optional momentum. Verify gradients and Hessian-vector products against
   numerical checks in FP64. Test shared parameters and residual paths.
2. **First comparison.** Implement the datasets and FP32 and simulated BF16
   weight profiles. Run a small paired subset in the browser. Validate seed
   pairing, rounding and metric timing. Show linked results and inspect a run.
3. **Full sweep.** Add WebGPU, batching, memory budgets and asynchronous
   readback. Run the proposed matrix. Check independent versus batched results
   and CPU versus GPU results within stated tolerances. Test pause, resume,
   cancellation, fallback and all three performance groups.
4. **Deep inspection.** Connect the DAG to the timeline, add exact recording,
   checkpoint replay and forks. Verify that incoming gradient contributions
   sum to the displayed adjoint. Test the inspector on fused operations.
5. **Optimize and expand.** Profile sweeps, specialize demonstrated bottlenecks,
   extend precision profiles and add the remaining model families. Connect the
   visual editor and expression language to the shared graph. Check that
   observation preserves the training trajectory within numerical tolerance.
6. **Publish later.** Serve the static app on GitHub Pages under `/webrun/`.
   Verify asset, worker and WASM paths and test both computation backends.

## Longer-term directions and open choices

Add image classification and modular arithmetic, multiclass cross-entropy,
AdamW, schedules and width scaling. Use these to explore signal propagation,
optimizer dynamics, feature learning, grokking and scaling.

Further research tools could include custom observable expressions, gradient
alignment, Hessian spectra, neural tangent kernels, representation similarity
and controlled interventions on activations or gradients in a forked run.

Details to resolve through experiments and design work include the default
capture budget for each device, the numerical tolerances for each precision
profile, the syntax of the expression language and which specialized kernels
produce a measurable speedup.
