# Working on Webrun

Start with the [local setup](../README.md#develop-locally). The browser runs the whole experiment. The main thread owns the interface and run history. Workers train, inspect checkpoints and evaluate custom metrics.

## Where to make a change

| Change | Start here | What to check |
| --- | --- | --- |
| Experiment option | [config.ts](../src/config.ts) | Defaults, registry constraints, imported configurations and expanded sweep axes |
| Experiment preset | [experiments.ts](../src/experiments.ts) feeds the [Experiment pane](../src/controls.tsx) and [library](../src/ExperimentLibrary.tsx) | Give each preset a unique title and configuration. Include the starting configuration in the sweep. The first two axes set the heatmap orientation. Verify the suggested chart, tensor and score. |
| Graph view | [graphLayout.ts](../src/graphLayout.ts), [tensorIdentity.tsx](../src/tensorIdentity.tsx) and [inspector.tsx](../src/inspector.tsx) | Keep every tensor reachable. Test narrow and wide layouts in both detail modes. Grouped layers must preserve external edges. |
| Dataset or batch sampling | [data.ts](../src/data.ts) | Reproducible data, validation split and batch IDs at any step |
| Architecture or objective | [graph.ts](../src/graph.ts) | Tensor shapes, parameter offsets, memory estimates and [equations](../src/setup.tsx) |
| Tensor operation or precision | [abi.ts](../src/abi.ts), [Rust graph](../engine/src/graph.rs) and [engine.ts](../src/engine.ts) | Forward pass, adjoints, Hessian-vector products and checkpoint round trips |
| WebGPU support | [gpu-layout.ts](../src/gpu-layout.ts), [gpu.ts](../src/gpu.ts) and [curvature.ts](../src/curvature.ts) | Compatibility checks, both shader command layouts and agreement with WASM |
| Sweep policy | [sweep.ts](../src/sweep.ts) and [execution.ts](../src/execution.ts) | Trial IDs, reuse, memory estimates and tasks that may share one dispatch |
| History and recovery | [run.ts](../src/run.ts), [storage.ts](../src/storage.ts) and [export.ts](../src/export.ts) | Forks, phase boundaries, saved checkpoints and exported measurements |
| Observable | [observables.ts](../src/observables.ts), [trace.ts](../src/trace.ts) and [metrics.tsx](../src/metrics.tsx) | Formula validation, replay and whether recording changes training |
| Monitoring panel | [Dashboard.tsx](../src/app/Dashboard.tsx), [plots.tsx](../src/plots.tsx) and [board.tsx](../src/board.tsx) | Stable panel IDs, saved order, spans, collapse, compact and phone layouts |
| Panel selection | [PanelPicker.tsx](../src/app/PanelPicker.tsx), [runPanels.ts](../src/app/runPanels.ts) and [UpdatePanels.tsx](../src/app/UpdatePanels.tsx) | Saved visibility overrides, per-run defaults, recorded row series and sampled matrix diagnostics |

## Follow a run

1. [main.tsx](../src/main.tsx) holds the editable draft separately from completed runs. `checked` applies the registry constraints. `validate` also checks custom expressions and compiles the graph.
2. [useTraining](../src/app/useTraining.ts) sends the task list to [worker.ts](../src/worker.ts). The scheduler groups compatible tasks and selects [WASM](../src/cpu.ts) or [WebGPU](../src/train-gpu.ts). CPU sweeps can use additional [workers](../src/lane.ts). Changes to messages belong in [protocol.ts](../src/protocol.ts).
3. Progress arrives in batches. `appendProgress` updates the run in place and the hook schedules a repaint. A sweep keeps display IDs in the original order while dispatching unfinished pilot trials first.
4. [useInspection](../src/app/useInspection.ts) and [useTrace](../src/app/useTrace.ts) replay checkpoints in separate WASM instances. The inspector checks the run, step, tensor and tab before displaying a response. Between recorded WebGPU states, replay uses WASM and small floating-point differences can accumulate.

## Invariants worth testing

- A state at step `t` precedes update `t`. Extending a run retains its measured endpoint exactly once. A fork takes the state at that step and evaluates the boundary with the new configuration.
- Checkpoint blocks contain parameters, optimizer moments and optional master weights. A transferred buffer is detached at the sender. Keep a separate copy when the sender still needs that state.
- Operation codes and shader command fields are binary interfaces. Changing dropdown order must leave the numerical mapping unchanged. The Rust and TypeScript operation tables are checked against one another.
- Training and curvature kernels share the first twelve command words. Both curvature paths use the [same Ritz residual and stopping rule](../engine/src/curve.rs).
- A new configuration field that changes graph shape, kernel layout or evaluation cadence can affect both `estimateSweep` and `groupTasks`. Include test cases where only that field differs.

## Performance-sensitive code

- The WASM backward pass reuses exact activation outputs. If an activation was rounded, differentiate from the original input. Keep each dot product in its original accumulation order when changing the matrix loops.
- [GPU training](../src/train-gpu.ts) reuses a single WASM graph to initialize and validate compatible lanes. Only GPU buffers hold the active optimizer states. Any new option that changes the graph or precision must be part of the batch key. The final training command includes layer offsets for one reduction dispatch per step.
- [Image inputs](../src/images.ts) use [versioned packs](datasets.md). Keep data layout, input widths, class targets and output widths consistent across Graph, the WASM feed and the GPU sample buffer.
- [Timing](../src/timing.ts) evaluates a forecast before consuming the current gradient. Only the first alarm retains its direction. A terminal checkpoint may hold the rolling window to resume an unfinished search. Branches run on independent copies in a [worker](../src/timing.worker.ts).
- [Dataset caching](../src/data.ts) assumes sample arrays are read-only. Include every new sampling option in the cache key. The model seed affects the batch order separately.
- [Inspection](../src/inspect.ts) keeps one source checkpoint. Forward scrubbing reuses replayed updates. Rewind reloads the source state. Replacing a checkpoint or crossing a training phase sends fresh state. Computing a decision surface invalidates the tensor summary.
- Charts cache complete paths separately from the focus marker. Append rows in order and replace the rows array when changing existing points. The dashboard uses both identity and length to detect new data.

## Checks

The domain suite validates each preset and expands its comparison through
the sweep editor's text format. The engine tests train every starting configuration.
Run `WEBRUN_PRESETS=1 node tests/engine.mjs` after building WASM to train all
659 sweep trials with their configured validation and Hessian probes.

Run `npm run check` for formatting, TypeScript and Rust lint checks. Run `node tests/domain.mjs` for sweep planning and run history without a browser. Run `npm test` for the production build, numerical references and browser checks. The [extended checks](../README.md#verify-and-publish) exercise a real GPU and the full sweep matrix.

Keep generated WASM and site output out of the source branch. The [release script](../scripts/pages.sh) publishes the built files to `gh-pages`.
