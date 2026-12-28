# From sharpness to the first loss rise

Press **P** and select **Edge of stability** or **Spike timing**. Click a
name to run it. The eye icon opens its settings, suggested observations
and matched sweep. The numbers below are examples from the included small
runs. They can change with seed, data, precision or backend.

## Three events to keep separate

Start with **Progressive sharpening**. In **Stability events** click each
landmark, then use **←** and **→** to inspect neighboring steps.

| Event | What triggered it in the example |
| --- | --- |
| First ratio above one, step 48 | The largest measured curvature crossed the local quadratic limit. |
| First 10% rise, step 80 | The loss reached at least 1.10 times its lowest value so far. |
| Largest jump, step 82 | The difference between consecutive training losses reached its maximum. |

![Full-batch run with a threshold crossing before the loss rise](stability.png)

On a fixed quadratic, gradient descent multiplies displacement in a Hessian
eigendirection by $1-\eta\lambda$. When this is below $-1$, the sign flips
at each update and the magnitude grows. A tiny component may take many
steps to become visible in the loss. Other directions can keep improving,
and both the direction and curvature can change.

Webrun plots $\eta_t\lambda_{\max}/[2(1+\beta)]$. Its velocity momentum
uses $v_{t+1}=\beta v_t+g_t$ and $w_{t+1}=w_t-\eta_t v_{t+1}$.
With constant coefficients the corresponding quadratic recurrence reaches
a root of $-1$ at $\eta\lambda=2(1+\beta)$. At zero momentum this is the
usual $2/\eta$ sharpness threshold. **Explore** shows how changing the
rate would scale the ratio at the current probe. It holds the weights and
Hessian fixed. To actually change the trajectory press **F** and fork.

### Experiments to try in order

- Compare **Below the edge**, **Crossing without a spike** and
  **Progressive sharpening**. Keep seed 7. At step 70 of the last run,
  fork and halve the learning rate. Which signal changes immediately?
- In **Self-stabilization after a burst**, go to the largest jump and
  press **J** to play backward. Then try **Repeated crossings on XOR**.
  Compare individual uphill steps with the trailing ten-step mean.
- Change one factor at a time with the width and depth, initialization,
  momentum, schedule, rounding and objective sweeps. **Near edge (%)**
  is the fraction of measured update ratios between 0.9 and 1.1.
- Compare **What the probe misses** with **Mini-batch noise at the edge**.
  A sparse probe can miss a maximum. A changing batch can raise loss even
  without growing displacement. Check the Lanczos residual and probe sample
  count. The ratio is a local reference in these settings. The terminal
  state has no next update.

For background, see [Cohen et al. on the edge of stability](https://arxiv.org/abs/2103.00065)
and [Damian, Nichani and Lee on self-stabilization](https://arxiv.org/abs/2209.15594).

## Forecast, then intervene

Run **Predict the first loss rise** to see curvature and timing together.
Next, choose **CIFAR-10 · Move one parameter**. Open **Timing lab** and
compare the dashed constant and changing gain forecasts with the recorded
loss. Press **Test shifts**. Select a request in the table to overlay it
with the untreated branch. The plot counts updates from the alarm, while
the table uses absolute training steps.

![Timing laboratory showing the effect of a four-step delay](timing.png)

The included CIFAR-10 example uses 256 fixed, pooled 8 × 8 RGB images, a
three-hidden-layer MLP of width 24 and centered half-squared loss. Both
seeds are 601. The first alarm occurs at 259. Constant gain predicts 279,
changing gain predicts 276 and the first rise is at 276. Try the matched
control before changing the seed.

| Requested shift | One-parameter rise | Matched-control rise |
| ---: | ---: | ---: |
| −4 | 272 | 276 |
| −2 | 274 | 276 |
| +2 | 278 | 276 |
| +4 | 280 | 276 |

These are browser-sized demonstrations with smaller networks and data
subsets. The example was selected to illustrate a successful intervention.
Use the sweeps and failure cases to examine how often it works elsewhere.

- **Fashion-MNIST · Sparse control** compares the dense and single-coordinate
  edit norms. In this example the +4 edit delays the rise from 128 to 132
  and increases the 32-step peak from about 0.621 to 0.645.
- **MNIST · Changing gain** and **CIFAR-10 · Short warning** let you compare
  the constant and changing estimates with different lead times.
- **CIFAR-10 · One noisy row** varies the fraction $\alpha$ of one randomly
  chosen example's gradient replaced at each update. Each draw uses an
  example from 40 extra training rows. All branches use the same draws and
  keep measuring the original fixed loss. Each noise level has its own
  untreated baseline.
- **Can we cancel the oscillation?** compares subtracting the entire
  estimated displacement with halving the rate for just the next step.
  Rescore the same branch losses at 5%, 10% and 20% after the alarm. This
  leaves the original alarm, forecast and intervention unchanged.
- **False alarm or late rise?** and **When the detector misses** separate
  a prediction with no hit in the window from an event before any alarm.
  Sweep medians omit missing errors. Always check the number of valid trials.

### What is available at the alarm?

For a fixed batch use constant-rate SGD, no momentum or decay and FP32 or
FP64. Set **Spike detector** to **Monitor** in Recording. Monitoring runs in
WASM and does not require a Hessian probe. Continuing at the same rate retains
the rolling window. A fork or rate change resets the filter while keeping the prior minimum
and any earlier event or alarm.

1. At step $K$ the [detector](../src/timing.ts) knows $L_K$ and the nominal
   updates $u_t=-\eta\nabla L_t$ through $K-1$. It filters them into
   $q_K=(u_{K-1}-3u_{K-2}+3u_{K-3}-u_{K-4})/16$. Write
   $r=\lVert q_K\rVert/\lVert q_{K-1}\rVert$ and
   $A_0=\lVert q_K\rVert(2r/(1+r))^4$.
2. Starting at step 12 the alarm requires $r>1.08$, adjacent cosines below
   −0.85 now and −0.50 one step earlier, and an estimated loss fraction
   $(1+r)A_0^2/(2\eta L_K)$ between $10^{-7}$ and $10^{-2}$. The first
   alarm or first 10% rise ends monitoring.
3. The changing-gain forecast clips $b=\log(r/r_{prev})$ to [0, 0.03].
   It uses $g=\log r+4b/(1+r)$, $A=A_0\exp(10b/(1+r)^2)$ and
   $G(j)=jg+bj(j+1)/2$. The background follows a clipped exponential trend
   from the last four steps. The growing mode contributes
   $(1+\exp(g+(j+1)b))A^2\exp(2G(j))/(2\eta)$ to the predicted loss.
   Constant gain sets $b=0$. The forecast checks the evolving minimum at
   every offset through 32.
4. For predicted offset $\tau$ and shift $\Delta$, the desired projection
   is $\delta=A[\exp(G(\tau)-G(\tau+\Delta))-1]$. With unit direction
   $v=q_K/\lVert q_K\rVert$, the dense edit is $\delta v$. The one-parameter
   edit adds $\delta/v_i$ at the largest absolute loading. The matched
   control spends the same norm on a median-loading coordinate in that tensor.
   Each branch checks for a rise immediately after the edit and tracks
   its own running minimum thereafter.

Export the timing JSON for all branch losses, the forecast inputs and the
selected scoring threshold. A completed branch without a hit has an empty
offset and a censored score of 33. The UI reports **No hit**. The run CSV
includes per-step curvature ratios, growth, cosine and implied loss fraction.
Sweep CSV includes the forecast and observed steps. A positive signed error
means the prediction was late.
