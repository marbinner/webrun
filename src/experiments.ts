import { base, checked, withDataset, type Axes, type Config } from './config'
import { profiles, studiedActivations, centeredProfiles } from './activationProfiles'
import type { Score } from './sweep'

export type Experiment = {
  title: string
  topic:
    | 'Standard'
    | 'Image classification'
    | 'Spike timing'
    | 'Edge of stability'
    | 'Optimization'
    | 'Signal flow'
    | 'Architectures'
    | 'Generalization'
    | 'Precision'
  question: string
  watch: string
  config: Config
  // The first two axes orient the heatmap. Additional axes become filters.
  axes: Axes
  score: Score
  chart?: 'With 2/η' | 'By layer'
  tensor?: string
  lab?: 'Cancellation' | 'Row mix'
}

// Small enough to explore on a CPU. Resolve against the same defaults and
// ranges as the editor, never against the user's current draft.
function setup(changes: Partial<Config>) {
  return checked({
    ...withDataset(base, changes.dataset ?? base.dataset),
    size: 256,
    width: 16,
    batch: 32,
    steps: 180,
    probe: 30,
    probeSize: 64,
    iters: 6,
    ...changes,
  })
}
const sgd = { optimizer: 'SGD', momentum: 0, lr: 0.1 }
const seed = [7, 11]

const edgeDefaults = {
  ...sgd,
  lr: 1.25,
  size: 128,
  batch: 128,
  steps: 160,
  probe: 2,
  probeSize: 0,
  iters: 8,
  valid: 8,
}
function edge(
  title: string,
  question: string,
  watch: string,
  settings: Partial<Config>,
  axes: Axes,
  score: Score = 'Peak edge ratio',
): Experiment {
  return {
    title,
    topic: 'Edge of stability',
    question,
    watch,
    config: setup({ ...edgeDefaults, ...settings }),
    axes,
    score,
  }
}
const timingDefaults = { ...edgeDefaults, timing: 'Monitor', backend: 'WASM', probe: 0, steps: 160 }
const imageTiming = {
  size: 128,
  batch: 128,
  width: 24,
  depth: 3,
  activation: 'GELU',
  resolution: 'Quarter',
}
function timing(
  title: string,
  question: string,
  watch: string,
  settings: Partial<Config>,
  axes: Axes,
  score: Score = 'Absolute forecast error',
): Experiment {
  return {
    title,
    topic: 'Spike timing',
    question,
    watch,
    config: setup({ ...timingDefaults, ...settings }),
    axes,
    score,
  }
}

const studies: Experiment[] = [
  edge(
    'Below the edge',
    'What does stable descent look like?',
    'Start at η = 0.5. Check the peak ratio and count upward loss steps. In the sweep, keep seed 7 fixed and raise the rate.',
    { lr: 0.5 },
    { lr: [0.2, 0.5, 0.8, 1.25], seed },
  ),
  edge(
    'Crossing without a spike',
    'Does sharpness above 2/η force an immediate rise?',
    'Jump to the first ratio above one. Advance one step at a time. Look for a positive loss change before sharpness falls again.',
    { lr: 1, steps: 240 },
    { lr: [0.8, 1, 1.1, 1.25], seed },
    'Near edge (%)',
  ),
  edge(
    'Progressive sharpening',
    'How long can the unstable direction grow quietly?',
    'Compare the first crossing, first 10% rise and steepest jump. Fork before the rise and cut η in half. Check the paired ratio after the fork.',
    { probe: 1, steps: 110 },
    { lr: [1.2, 1.25, 1.35], seed },
    'First 10% rise',
  ),
  edge(
    'Repeated crossings on XOR',
    'How long can training stay near the edge?',
    'Look for repeated excursions around one. Compare raw loss with its trailing average. The sweep counts probes in the 0.9–1.1 band.',
    { dataset: 'XOR', steps: 320, probe: 4 },
    { lr: [1, 1.25, 1.5], seed },
    'Near edge (%)',
  ),
  edge(
    'Self-stabilization after a burst',
    'How does sharpness respond to a large loss jump?',
    'Try reverse replay from the steepest jump. Follow the edge ratio through the burst and check whether loss recovers without changing the learning rate.',
    { lr: 1.5, steps: 120, probe: 1 },
    { lr: [1.25, 1.5, 1.6], seed },
  ),
  edge(
    'Width, depth and the edge',
    'Which architectures start above the edge?',
    'Inspect step zero. Compare initial curvature and the steepest jump with depth fixed, then vary depth at fixed width.',
    { width: 8 },
    { width: [8, 16, 32], depth: [1, 2, 4] },
  ),
  edge(
    'The role of initialization',
    'How much does the seed move the first burst?',
    'Keep the same 128 examples. Hold the initialization scale fixed and compare the first 10% rise across seeds. Missing cells have no hit.',
    { seed: 11 },
    { seed: [7, 11, 19, 31], scale: [0.7, 1] },
    'First 10% rise',
  ),
  edge(
    'Momentum changes the threshold',
    'Why can loss rise below the heavy-ball limit?',
    'Use 2(1+β)/η for this unnormalized velocity update. Early oscillations can occur below the local stability boundary.',
    { momentum: 0.9 },
    { momentum: [0, 0.5, 0.9], lr: [0.6, 1.25, 2] },
  ),
  edge(
    'A moving edge',
    'Can cosine decay defuse a burst?',
    'Compare constant and decaying rates from identical weights. Watch how η changes the ratio even when the eigenvalue increases.',
    { schedule: 'Cosine', steps: 240 },
    { schedule: ['Constant', 'Cosine', 'Linear'], lr: [1.25, 1.5] },
    'Near edge (%)',
  ),
  edge(
    'Mini-batch noise at the edge',
    'Can the full-data Hessian predict noisy batch loss?',
    'Each Hessian uses all 128 examples. Training loss uses a changing batch. Compare validation loss and treat the ratio only as a reference.',
    { batch: 32 },
    { batch: [16, 32, 64, 128], lr: [0.5, 1.25] },
    'Validation loss',
  ),
  edge(
    'What the probe misses',
    'Can coarse probes hide sharpness peaks?',
    'Hold the optimizer fixed and change only probe spacing and Lanczos iterations. Check whether the measured maximum and residual agree.',
    { probe: 10, iters: 4 },
    { probe: [1, 5, 10], iters: [4, 10] },
  ),
  edge(
    'Rounding near instability',
    'How do rounded updates shift the loss burst?',
    'Check stalled updates around the first crossing. Compare FP32 against BF16 with and without master weights. The Hessian models the smooth loss.',
    { precision: 'BF16', backend: 'WASM' },
    { precision: ['FP32', 'BF16', 'BF16 + master'], lr: [1, 1.25] },
    'First 10% rise',
  ),
  edge(
    'A different objective',
    'Does a different objective move the threshold?',
    'For MSE, compare the ratio across learning rates before comparing loss magnitudes. The output is a sigmoid probability.',
    { loss: 'MSE', lr: 3 },
    { loss: ['MSE', 'Cross-entropy'], lr: [1, 2, 3] },
  ),
  timing(
    'Predict the first loss rise',
    'How early can four updates reveal a growing oscillation?',
    'Open the timing lab. Jump to the alarm, compare constant and changing gain, then reveal the measured crossing. Follow the Hessian in parallel.',
    { probe: 2, steps: 128 },
    { lr: [1.2, 1.25, 1.4], seed },
  ),
  timing(
    'CIFAR-10 · Move one parameter',
    'Can a single coordinate move a loss rise by four steps?',
    'This browser-sized example uses 256 fixed images and a smaller MLP. At the alarm, test ±2 and ±4. Contrast the top coordinate, dense direction and matched control. Check peak loss after delays.',
    {
      ...imageTiming,
      dataset: 'CIFAR-10',
      size: 256,
      batch: 256,
      seed: 601,
      dataSeed: 601,
      loss: 'Half-squared',
      lr: 0.18,
      steps: 305,
      valid: 25,
    },
    { lr: [0.18, 0.22], seed: [601, 602] },
  ),
  timing(
    'Fashion-MNIST · Sparse control',
    'How much larger is the sparse edit than a dense one?',
    'Use the residual model. Compare edit norms and actual shifts for the same signed projection. Check whether delaying the event increases the peak.',
    { ...imageTiming, dataset: 'Fashion-MNIST', model: 'Residual', depth: 4, lr: 0.04 },
    { lr: [0.04, 0.08], seed },
  ),
  timing(
    'MNIST · Changing gain',
    'Does growth speed up before the event?',
    'Compare the changing-gain forecast to the constant-gain estimate, then try the current gain and fixed 1.5 edit rules.',
    { ...imageTiming, dataset: 'MNIST', lr: 0.12 },
    { lr: [0.08, 0.12, 0.16], seed },
  ),
  timing(
    'CIFAR-10 · Short warning',
    'What changes when there are only a few steps of warning?',
    'Use cross-entropy and a smaller fixed batch. Compare different rates. Requests earlier than the alarm are unavailable.',
    { ...imageTiming, dataset: 'CIFAR-10', lr: 0.16, steps: 96 },
    { lr: [0.12, 0.16, 0.22], seed },
  ),
  {
    ...timing(
      'CIFAR-10 · One noisy row',
      'How much fresh noise spoils a timing edit?',
      'In Timing lab, test shifts with row mix α = 0, then 0.01 and 1. Each step replaces that fraction of one example’s gradient. Compare each change with its own untreated baseline.',
      {
        ...imageTiming,
        dataset: 'CIFAR-10',
        size: 256,
        batch: 256,
        seed: 601,
        dataSeed: 601,
        loss: 'Half-squared',
        lr: 0.22,
        steps: 200,
        valid: 25,
      },
      { lr: [0.22, 0.24], seed: [601, 602] },
    ),
    lab: 'Row mix',
  },
  {
    ...timing(
      'Can we cancel the oscillation?',
      'Does removing the entire estimated mode prevent a rise?',
      'Compare dense cancellation with one half-size SGD step. Watch for a later, larger peak. After testing, rescore the same trajectories at 5%, 10% and 20%.',
      { lr: 1.2, probe: 1, steps: 120 },
      { lr: [1.1, 1.2, 1.25], seed },
    ),
    lab: 'Cancellation',
  },
  timing(
    'False alarm or late rise?',
    'What if the forecast crossing never happens?',
    'Look for an alarm with no observed crossing in the 32-step window. Contrast this with the silent lower-rate run. Missing events are not zero errors.',
    { lr: 1, steps: 180, probe: 4 },
    { lr: [0.5, 1, 1.1, 1.25], seed },
    'First 10% rise',
  ),
  timing(
    'When the detector misses',
    'Can a loss rise precede the first eligible alarm?',
    'This initialization can rise almost immediately. The detector starts at step 12 and stops at the first event. Compare with smaller rates.',
    { ...imageTiming, dataset: 'CIFAR-10', lr: 0.6, steps: 64 },
    { lr: [0.16, 0.28, 0.6], seed },
    'First 10% rise',
  ),
]

const imagePresets: Experiment[] = ['MNIST', 'Fashion-MNIST', 'CIFAR-10'].map((dataset) => ({
  topic: 'Image classification',
  title: dataset + ' · Image classifier',
  question: 'How much can a small MLP learn from ' + dataset + ' pixels?',
  watch:
    'Select a held-out image, then scrub the timeline to watch its predicted class. Compare training and validation losses. In Data, change the resolution to Native for the original pixels.',
  config: setup({
    dataset,
    activation: 'ReLU',
    width: 32,
    depth: 1,
    steps: 100,
    size: 512,
    valid: 10,
    probe: 0,
    lr: 0.003,
  }),
  axes: { width: [16, 32], seed },
  score: 'Accuracy',
}))

export const dipExperiment: Experiment = {
  title: 'Gaussian Dip · Spirals',
  topic: 'Signal flow',
  question: 'How does a gentler activation change learning in a deep network?',
  watch:
    'Slide the preview from 4 to 32 layers. Watch the slope range narrow, then compare the two dips in the sweep. At 4 layers they give identical results. At 32, compare step 40 with the final step for each seed.',
  config: setup({
    dataset: 'Spirals',
    noise: 0.1,
    activation: 'Gaussian Dip',
    // Keep the same arithmetic for both seeds, variants and all three depths.
    backend: 'WASM',
    init: 'Normal',
    depth: 12,
    width: 48,
    size: 512,
    batch: 64,
    lr: 0.001,
    steps: 200,
    valid: 8,
    probe: 50,
  }),
  axes: { depth: [4, 12, 32], activation: ['Gaussian Dip', 'Fixed Dip'], seed },
  score: 'Accuracy',
  tensor: 'Gaussian Dip',
}

const questions = {
  'Rational Bend': 'Can a centered curve reduce sensitivity to the starting signal size?',
  'Damped Bend': 'How much do individual networks differ at initialization?',
  'Moment Balance': 'Can the activation pull the mean square back toward one?',
  'Centered Huber': 'What changes when a quadratic center meets straight tails?',
  'Centered Dip': 'What if the Gaussian dip has zero mean at initialization?',
}

export const profileExperiments: Experiment[] = studiedActivations.map((activation) => {
  const bend = activation === 'Rational Bend' || activation === 'Damped Bend'
  return {
    title: activation + ' · Spirals',
    topic: 'Signal flow',
    question: questions[activation],
    watch: bend
      ? 'Compare the average in Signal with the median and the middle 80% of random networks in Spread. Try initial mean squares of 1 and 2. The sweep trains all six curves at two depths with matched seeds.'
      : 'Compare the curve with another activation in Shape. In Signal, vary the starting mean square to see how it changes through idealized layers. The sweep trains Moment Balance, Centered Huber and both Gaussian variants with matched seeds.',
    config: setup({
      ...dipExperiment.config,
      activation,
      depth: activation === 'Damped Bend' ? 32 : 12,
    }),
    axes: {
      activation: bend ? [...profiles] : [...centeredProfiles, 'Gaussian Dip'],
      depth: [12, 32],
      seed,
    },
    score: 'Validation loss',
    tensor: activation,
  }
})

export const bandRnn: Experiment = {
  title: 'Band 0.75 · RNN',
  topic: 'Signal flow',
  question: 'How much of a signal survives repeated activation?',
  watch:
    'Move the initial state across ±0.75 in the scalar example. Then inspect R1 in Graph as the RNN reads MNIST one row at a time. Compare Band and tanh on 7 and 14 rows in the sweep.',
  config: setup({
    model: 'RNN',
    dataset: 'MNIST',
    resolution: 'Quarter',
    noise: 0,
    activation: 'Band 0.75',
    backend: 'WASM',
    depth: 1,
    width: 32,
    size: 512,
    lr: 0.004,
    steps: 200,
    valid: 10,
    probe: 0,
  }),
  axes: { resolution: ['Quarter', 'Half'], activation: ['Band 0.75', 'Tanh'], seed },
  score: 'Accuracy',
  tensor: 'R1',
}

export const bandMlp: Experiment = {
  title: 'Band 0.75 · MLP',
  topic: 'Signal flow',
  question: 'Can a network with a linear interval learn a curved boundary?',
  watch:
    'Move the input past ±0.75 to see where the activation bends. Scrub the training timeline to see the boundary take shape. Compare validation accuracy at two depths with the same seeds.',
  config: setup({
    dataset: 'Spirals',
    noise: 0.1,
    activation: 'Band 0.75',
    backend: 'WASM',
    depth: 4,
    width: 32,
    size: 512,
    lr: 0.004,
    steps: 200,
    valid: 10,
    probe: 40,
  }),
  axes: { depth: [2, 4], activation: ['Band 0.75', 'Tanh'], seed },
  score: 'Accuracy',
  tensor: 'Band 0.75',
}

export const experiments: Experiment[] = [
  {
    title: 'Two moons · MLP',
    topic: 'Standard',
    question: 'How does a tanh network learn the bend between the moons?',
    watch:
      'Play the first 100 steps and watch the decision boundary curve. Compare widths at the same seed.',
    config: checked(base),
    axes: { width: [8, 32], seed },
    score: 'Validation loss',
  },
  {
    title: 'Logistic regression',
    topic: 'Standard',
    question: 'How well can a single straight boundary separate the moons?',
    watch:
      'Look for the errors near the tips of both moons. Compare with the default MLP on the same data.',
    config: checked({ ...base, ...sgd, model: 'Linear', lr: 0.3 }),
    axes: { lr: [0.1, 0.3], seed },
    score: 'Accuracy',
  },
  {
    title: 'XOR · Tiny MLP',
    topic: 'Standard',
    question: 'How many hidden units does it take to separate opposite quadrants?',
    watch:
      'Inspect the four tanh activations in Graph, then check how often a narrower model finds both diagonals.',
    config: setup({ dataset: 'XOR', noise: 0, depth: 1, width: 4, lr: 0.04, steps: 300 }),
    axes: { width: [2, 4, 8], seed },
    score: 'Accuracy',
    tensor: 'Tanh',
  },
  {
    title: 'Circles · ReLU',
    topic: 'Standard',
    question: 'How does a ReLU network build a round boundary from straight segments?',
    watch:
      'Compare the corners of the learned boundary at different widths. Inspect the fraction of zero ReLU outputs.',
    config: setup({ dataset: 'Circles', noise: 0.08, activation: 'ReLU', init: 'He' }),
    axes: { width: [4, 16, 32], seed },
    score: 'Validation loss',
    tensor: 'ReLU',
  },
  {
    title: 'Spirals · SiLU',
    topic: 'Standard',
    question: 'Does adding hidden layers help follow the spiral arms?',
    watch: 'Watch the two arms take shape. Compare how close each boundary gets to the center.',
    config: setup({
      dataset: 'Spirals',
      noise: 0.04,
      activation: 'SiLU',
      depth: 3,
      width: 32,
      steps: 360,
    }),
    axes: { depth: [1, 3], seed },
    score: 'Accuracy',
  },
  {
    title: 'Teacher · MSE',
    topic: 'Standard',
    question: 'Can a small student learn the teacher’s labels with squared error?',
    watch: 'Compare validation accuracy across objectives. Their loss values use different scales.',
    config: setup({ dataset: 'Teacher', noise: 0.03, loss: 'MSE', steps: 300 }),
    axes: { loss: ['MSE', 'Cross-entropy'], seed },
    score: 'Accuracy',
  },
  {
    title: 'Deep linear',
    topic: 'Standard',
    question: 'What changes when the same linear decision rule is split across several matrices?',
    watch:
      'Follow the gradient norms of the first and last layers. Check that the boundary stays straight.',
    config: setup({ ...sgd, model: 'Deep linear', depth: 3, lr: 0.05 }),
    axes: { depth: [1, 3, 5], seed },
    score: 'Training loss',
    chart: 'By layer',
  },
  {
    title: 'Residual MLP',
    topic: 'Standard',
    question: 'How does a shortcut affect the early layers of a deep model?',
    watch:
      'Follow the dashed paths in Graph. Compare the first layer’s gradient norm with shortcuts on and off.',
    config: setup({ model: 'Residual', depth: 4, lr: 0.005 }),
    axes: { model: ['MLP', 'Residual'], seed },
    score: 'Validation loss',
    chart: 'By layer',
  },
  {
    title: '1D CNN',
    topic: 'Standard',
    question: 'Can shared filters over two coordinates learn XOR?',
    watch:
      'Inspect the zero-padded patches and follow each coordinate through the filters and token mean.',
    config: setup({
      model: 'CNN',
      dataset: 'XOR',
      width: 8,
      activation: 'ReLU',
      init: 'He',
      noise: 0.02,
    }),
    axes: { width: [4, 8], seed },
    score: 'Accuracy',
    tensor: '1D patches',
  },
  {
    title: 'Tiny Transformer',
    topic: 'Standard',
    question: 'Where does each coordinate attend when the model classifies two moons?',
    watch:
      'The first two rows of Softmax are one sample’s attention matrix. Compare the two rows early and late in training.',
    config: setup({
      model: 'Transformer',
      depth: 1,
      width: 8,
      lr: 0.005,
      activation: 'SiLU',
      probeSize: 32,
    }),
    axes: { width: [4, 8], seed },
    score: 'Validation loss',
    tensor: 'Softmax',
  },
  {
    title: 'SGD with momentum',
    topic: 'Standard',
    question: 'Does momentum speed up a small mini-batch run?',
    watch:
      'Compare the loss curves with and without momentum. Inspect the momentum buffer for W1 in Graph.',
    config: setup({ ...sgd, momentum: 0.9, batch: 16, steps: 300 }),
    axes: { momentum: [0, 0.9], seed },
    score: 'Training loss',
    tensor: 'W1',
  },
  {
    title: 'BF16 weights',
    topic: 'Standard',
    question: 'What changes when the forward pass uses a BF16 copy of FP32 weights?',
    watch:
      'Switch between Value and Master weight in Graph. Compare validation loss with the FP32 baseline.',
    config: setup({ precision: 'BF16 + master', backend: 'WASM' }),
    axes: { precision: ['FP32', 'BF16 + master'], seed },
    score: 'Validation loss',
    tensor: 'W1',
  },
  dipExperiment,
  ...profileExperiments,
  bandRnn,
  bandMlp,
  ...imagePresets,
  {
    title: 'Edge of stability',
    topic: 'Edge of stability',
    question: 'How close does the largest Hessian eigenvalue get to 2/η during full-batch descent?',
    watch:
      'Line up loss spikes with the dashed 2/η reference. Fork just before a spike and halve the learning rate.',
    config: setup({
      ...sgd,
      lr: 1.25,
      size: 128,
      batch: 128,
      steps: 240,
      probe: 5,
      probeSize: 0,
      iters: 10,
      valid: 5,
    }),
    axes: { lr: [0.5, 1, 1.25, 1.5], width: [8, 16], seed },
    score: 'Hessian λmax',
    chart: 'With 2/η',
  },
  ...studies,
  {
    title: 'Momentum and overshoot',
    topic: 'Optimization',
    question: 'When does momentum help a network escape a plateau, and when does it overshoot?',
    watch:
      'Compare the early loss oscillations across momentum values. Use the same step size and seed for each pair.',
    config: setup({ ...sgd, momentum: 0.9, lr: 0.3, batch: 128, size: 128, dataset: 'Circles' }),
    axes: { lr: [0.03, 0.1, 0.3], momentum: [0, 0.7, 0.9, 0.97], seed },
    score: 'Training loss',
  },
  {
    title: 'Mini-batch noise',
    topic: 'Optimization',
    question: 'How much does the gradient fluctuate when you shrink the batch?',
    watch:
      'Compare the jagged training curve with the smoother validation curve. All trials take the same number of updates, so larger batches see more examples.',
    config: setup({ ...sgd, lr: 0.2, batch: 4, valid: 5, noise: 0.24 }),
    axes: { batch: [4, 16, 64, 256], lr: [0.05, 0.2], seed },
    score: 'Gradient norm',
    tensor: 'W1',
  },
  {
    title: 'Optimizer sensitivity',
    topic: 'Optimization',
    question: 'Does a learning rate that works for AdamW also work for SGD?',
    watch:
      'Read across each optimizer’s row to find a useful range. SGD uses momentum 0.9. Check both seeds before picking a winner.',
    config: setup({ dataset: 'Spirals', noise: 0.06, lr: 0.01, activation: 'SiLU' }),
    axes: { lr: [0.001, 0.01, 0.05, 0.1], optimizer: ['SGD', 'AdamW', 'AdaGrad', 'RMSProp'], seed },
    score: 'Validation loss',
  },
  {
    title: 'Learning rate schedules',
    topic: 'Optimization',
    question: 'What changes when the learning rate approaches zero at the end of training?',
    watch:
      'Match the learning rate panel to the last 50 steps of loss. The schedules share a starting rate but spend different amounts of time at high rates.',
    config: setup({ dataset: 'Teacher', lr: 0.04, schedule: 'Cosine', noise: 0.08 }),
    axes: { lr: [0.01, 0.04, 0.1], schedule: ['Constant', 'Cosine', 'Linear'], seed },
    score: 'Validation loss',
  },
  {
    title: 'Vanishing gradients',
    topic: 'Signal flow',
    question: 'How much of the loss signal reaches the first layer of a deep sigmoid network?',
    watch:
      'Scrub to step 0 and compare the gradient norms of the first and last layers. In Graph, compare W1 against the readout.',
    config: setup({ ...sgd, depth: 6, activation: 'Sigmoid', dataset: 'Circles' }),
    axes: { depth: [2, 4, 6], activation: ['Sigmoid', 'Tanh', 'SiLU'], seed },
    score: 'Training loss',
    chart: 'By layer',
    tensor: 'W1',
  },
  {
    title: 'Residual shortcuts',
    topic: 'Signal flow',
    question: 'Do skip connections keep gradients alive as the network gets deeper?',
    watch:
      'Compare the plain and residual models at the same depth. Inspect the two gradient contributions at the first skip connection in Graph.',
    config: setup({ model: 'Residual', depth: 5, dataset: 'XOR', lr: 0.006, scale: 0.7 }),
    axes: { depth: [2, 5, 7], model: ['MLP', 'Residual'], seed },
    score: 'Accuracy',
    chart: 'By layer',
    tensor: 'Tanh',
  },
  {
    title: 'ReLU at initialization',
    topic: 'Signal flow',
    question: 'How does initialization affect the fraction of activations that are exactly zero?',
    watch:
      'Open Graph at step 0. Read Zeros for each ReLU and compare the gradient scales. A zero on one batch alone does not establish a dead unit.',
    config: setup({
      activation: 'ReLU',
      depth: 4,
      init: 'He',
      dataset: 'Spirals',
      noise: 0.05,
      lr: 0.005,
    }),
    axes: { scale: [0.4, 1, 1.6], init: ['Xavier', 'He', 'Normal'], seed },
    score: 'Gradient norm',
    chart: 'By layer',
    tensor: 'ReLU',
  },
  {
    title: 'Two paths, one gradient',
    topic: 'Signal flow',
    question: 'How do gradients combine when two branches reuse the same hidden tensor?',
    watch:
      'In Graph, select h. Switch between the two Via signals and add their values at one index. Compare the sum with Gradient.',
    config: setup({
      model: 'Custom',
      dataset: 'XOR',
      graph: 'h = tanh(dense(x, 16))\nbranch = sin(dense(h, 16))\nout = dense(add(h, branch), 1)',
    }),
    axes: { scale: [0.5, 1, 2], lr: [0.003, 0.012], seed },
    score: 'Accuracy',
    tensor: 'h',
  },
  {
    title: 'Can a line solve XOR?',
    topic: 'Architectures',
    question: 'Can adding depth alone bend a linear decision boundary?',
    watch:
      'Open a trial for each architecture and scrub the decision boundary. Deep linear layers still compose to one affine map.',
    config: setup({ dataset: 'XOR', noise: 0, width: 8, lr: 0.02 }),
    axes: { model: ['Linear', 'Deep linear', 'MLP'], seed: [7, 11, 19] },
    score: 'Accuracy',
  },
  {
    title: 'Fitting spirals',
    topic: 'Architectures',
    question: 'How many hidden units does it take to follow the inner turns of the spirals?',
    watch:
      'Look at the center of the decision boundary and compare the validation points. Try sinusoidal activations at the same width.',
    config: setup({
      dataset: 'Spirals',
      activation: 'Sin',
      width: 32,
      steps: 300,
      noise: 0.04,
      scale: 1.5,
    }),
    axes: { width: [4, 16, 32], activation: ['Tanh', 'ReLU', 'Sin'], seed },
    score: 'Accuracy',
  },
  {
    title: 'Attention in two dimensions',
    topic: 'Architectures',
    question: 'When each coordinate is a token, how strongly does it attend to the other coordinate?',
    watch:
      'In Graph, inspect Softmax. Each pair of rows is a 2 × 2 attention matrix for one example. Compare the diagonal entries early and late.',
    config: setup({
      model: 'Transformer',
      dataset: 'XOR',
      depth: 1,
      width: 8,
      batch: 16,
      size: 128,
      lr: 0.005,
      steps: 120,
      noise: 0,
      probeSize: 16,
      iters: 4,
    }),
    axes: { width: [4, 8, 16], depth: [1, 2], seed },
    score: 'Accuracy',
    tensor: 'Softmax',
  },
  {
    title: 'Convolution on coordinates',
    topic: 'Architectures',
    question: 'Can a shared filter and mean pooling learn concentric decision regions?',
    watch:
      'Inspect 1D patches in Graph to see the zero padding around the two coordinates. Compare with an MLP at equal width and check parameter counts.',
    config: setup({ model: 'CNN', dataset: 'Circles', width: 8, activation: 'ReLU', init: 'He' }),
    axes: { width: [4, 8, 16], model: ['CNN', 'MLP'], seed },
    score: 'Accuracy',
    tensor: '1D patches',
  },
  {
    title: 'Memorizing noisy moons',
    topic: 'Generalization',
    question: 'When does fitting a tiny, noisy training set start hurting validation loss?',
    watch:
      'Find the minimum of validation loss and scrub forward. Switch the boundary overlay to Validation to see which regions changed.',
    config: setup({
      size: 48,
      batch: 48,
      width: 32,
      noise: 0.36,
      activation: 'ReLU',
      steps: 450,
      valid: 5,
      probeSize: 0,
      probe: 50,
    }),
    axes: { width: [8, 32], noise: [0.12, 0.36], seed },
    score: 'Validation loss',
  },
  {
    title: 'Teacher and student',
    topic: 'Generalization',
    question: 'How much data does a narrow student need to imitate a fixed nonlinear teacher?',
    watch:
      'Compare accuracy at equal sample counts. The teacher is fixed across trials. Larger sample counts also enlarge the held-out set.',
    config: setup({
      dataset: 'Teacher',
      width: 4,
      depth: 1,
      size: 128,
      noise: 0,
      lr: 0.03,
      probeSize: 32,
      steps: 240,
    }),
    axes: { size: [32, 128, 512], width: [2, 4, 16], seed },
    score: 'Accuracy',
  },
  {
    title: 'Loss and saturation',
    topic: 'Generalization',
    question: 'How do confidently wrong predictions affect the gradients of two classification losses?',
    watch:
      'In Graph, inspect Logits at step 0. Compare gradients under cross-entropy and squared probability error. Use accuracy to compare the two objectives.',
    config: setup({ dataset: 'Moons', loss: 'MSE', scale: 3, ...sgd, lr: 0.2 }),
    axes: { scale: [1, 3, 5], loss: ['Cross-entropy', 'MSE'], seed },
    score: 'Accuracy',
    tensor: 'Logits',
  },
  {
    title: 'Weight decay',
    topic: 'Generalization',
    question: 'What does shrinking weights do to the learned boundary on a noisy dataset?',
    watch:
      'Compare parameter norm and validation loss at the same learning rate. Inspect the boundary near points where the two classes overlap.',
    config: setup({ dataset: 'Circles', size: 96, noise: 0.25, decay: 0.1, lr: 0.02, steps: 240 }),
    axes: { decay: [0, 0.01, 0.1, 0.5], lr: [0.005, 0.02], seed },
    score: 'Validation loss',
  },
  {
    title: 'Lost updates in BF16',
    topic: 'Precision',
    question: 'How often is an SGD update too small to change a stored weight?',
    watch:
      'Watch Stalled updates, then inspect W1. Compare direct rounding with stochastic rounding and an FP32 master copy using matched seeds.',
    config: setup({ ...sgd, precision: 'BF16', lr: 0.001, backend: 'WASM' }),
    axes: {
      lr: [0.001, 0.01, 0.1],
      precision: ['FP32', 'BF16', 'BF16 stochastic', 'BF16 + master'],
      seed,
    },
    score: 'Stalled updates',
    tensor: 'W1',
  },
  {
    title: 'Two FP8 formats',
    topic: 'Precision',
    question: 'How do exponent and mantissa bits affect training with an FP32 master copy?',
    watch:
      'Compare stored and master weights in Graph. Look at validation loss alongside the fraction of unchanged weights. Arithmetic stays in FP32.',
    config: setup({ precision: 'FP8 E4M3 + master', dataset: 'Circles', lr: 0.01, backend: 'WASM' }),
    axes: {
      lr: [0.001, 0.01],
      precision: ['FP32', 'FP16 + master', 'FP8 E4M3 + master', 'FP8 E5M2 + master'],
      seed,
    },
    score: 'Validation loss',
    tensor: 'W1',
  },
  {
    title: 'Rounding the backward pass',
    topic: 'Precision',
    question: 'What happens if only the backward signals are rounded?',
    watch:
      'Keep weights and activations in FP32. In Graph, compare zeros in W1 gradients as the adjoint format changes. Open the FP32 trial as a reference.',
    config: setup({ gradFormat: 'FP8 E4M3', depth: 4, backend: 'WASM' }),
    axes: { depth: [2, 4], gradFormat: ['FP32', 'BF16', 'FP8 E4M3', 'FP8 E5M2'], seed },
    score: 'Gradient norm',
    chart: 'By layer',
    tensor: 'W1',
  },
]

export const topics = [...new Set(experiments.map((e) => e.topic))]
const byConfig = new Map(experiments.map((e) => [JSON.stringify(e.config), e]))
export function presetFor(config: Config) {
  return byConfig.get(JSON.stringify(config))
}
