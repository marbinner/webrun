# Webrun

Webrun is a planned browser-based playground for exploring how small neural
networks learn. Training and analysis will run locally, with WebGPU acceleration
and a WebAssembly CPU backend.

The goal is to make it easy to move from a comparison across hundreds of
training runs to a single tensor at a specific step.

- Sweep hyperparameters across shared random seeds.
- Compare loss, gradient norms, and the largest Hessian eigenvalue over time.
- Explore the computation graph and inspect each tensor's values and gradients.

The project is in the design stage. There is no runnable build yet.
