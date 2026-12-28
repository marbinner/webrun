# Webrun design plan

**Status** — Discussion draft. The repository is initialized. Implementation and
GitHub Pages deployment are still ahead. The product goals below come from our
discussion. The architecture, example settings and milestones are proposals.

## What Webrun should make easy

Run small neural networks entirely in the browser to build intuition about deep
learning theory. The first priority is comparing many short runs across
hyperparameters and seeds. From any surprising result, a user should be able to
follow the evidence down to a particular step, example, tensor and gradient.

The first experiment should answer a concrete question. **How does changing
the learning rate affect stability, and how consistent is the effect across
initializations?**

1. Pick a small MLP and a dataset. Choose eight learning rates and eight seeds.
2. Run all 64 combinations. See results as they arrive, including failed runs.
3. Compare median loss, variation across seeds and the frequency of divergence.
   Select a cell to compare two rates with the same initialization.
4. Scrub to a loss spike. Inspect curvature, layer gradients and the network
   graph at that same step. Select a tensor to see its values and backward signal.
5. Fork from an earlier checkpoint, change the rate and compare the resulting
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

An illustrative config for the first experiment, with syntax still open

```yaml
dataset: { kind: sine, samples: 128 }
model: { kind: mlp, hidden: [32, 32], activation: tanh, init: xavier_uniform }
objective: { kind: mse, reduction: mean }
optimizer: { kind: sgd, momentum: 0 }
training: { steps: 500, batch: full }
sweep:
  optimizer.lr: { scale: log, min: 0.01, max: 1.0, count: 8 }
  seed: [1, 2, 3, 4, 5, 6, 7, 8]
observe:
  loss: { every: 1 }
  gradient_norm: { every: 1, groups: [global, layer] }
  hessian_max: { every: 50, data: full, method: lanczos }
```

Derive separate random streams for initialization, data, minibatches, stochastic
layers and probes. Match seeds across comparable settings. Reordering a sweep,
changing the number of runs in a batch or enabling a probe should leave the
random draws for each run unchanged.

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

## Proposed implementation

- **TypeScript UI** for the config editor, linked charts, DAG and tensor inspector.
- **Rust compiled to WebAssembly in a worker** for the registry, graph,
  differentiation, sweep scheduling, memory planning and CPU execution. Keep
  the core runnable natively for development tests.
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

Benchmark end-to-end sweep time, time to first plot, peak memory, responsiveness
and measurement overhead. Compare cold and warm execution, with and without
curvature probes. Use those results to choose backend and batch size. Explore
fused updates, specialized matrix kernels and multiple steps per workgroup for
tiny models after the general path is correct.

## Interaction design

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

1. **Reference engine.** Build the typed config, small CPU graph, MLP, MSE and
   full-batch SGD. Verify gradients and Hessian-vector products numerically.
   Test shared parameters and residual paths.
2. **First complete sweep.** Run the 64 combinations in the browser. Show
   linked results, seed comparisons and the default metrics. Verify that
   independently executed and batched runs agree within stated tolerances.
3. **Acceleration.** Add WebGPU, batching, memory budgets and asynchronous
   readback. Compare CPU and GPU results. Test fallback, pause and cancellation.
4. **Deep inspection.** Connect the DAG to the timeline, add exact recording,
   checkpoint replay and forks. Verify that incoming gradient contributions
   sum to the displayed adjoint. Test the inspector on fused operations.
5. **Optimize and expand.** Profile real sweeps, specialize demonstrated
   bottlenecks and add components through the registry. Check that enabling
   observation preserves the training trajectory within numerical tolerance.
6. **Publish later.** Serve the static app on GitHub Pages under `/webrun/`.
   Verify asset, worker and WASM paths and test both computation backends.

## Longer-term directions and open choices

Extend to deep linear networks, CNNs, residual networks and small transformers.
Add teacher–student tasks, image classification and modular arithmetic, along
with cross-entropy, momentum, AdamW, schedules, initialization and width scaling.
Use these to explore signal propagation, optimizer dynamics, feature learning,
grokking and scaling.

Further research tools could include custom observable expressions, gradient
alignment, Hessian spectra, neural tangent kernels, representation similarity
and controlled interventions on activations or gradients in a forked run.

Still open for discussion

- How large should a typical model and sweep be on the target devices?
- Which graph and differentiation components should we own or reuse?
- How much exact tensor history should be recorded by default, and what
  slowdown or storage use is acceptable for curvature and replay?
- How far should the first release go beyond declarative configuration toward
  user-programmable models, objectives and interventions?
