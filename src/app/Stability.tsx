import { useMemo, useState, useEffect } from 'react'
import { ArrowRight, Download, Play } from 'lucide-react'
import { type Run, configAt, last } from '../run'
import type { Analysis } from '../stability'
import { lrAt } from '../config'
import { imageSources } from '../images'
import { fmt } from '../format'
import { download } from '../export'
import { horizon, methods, cancellation, crossing, type Request, type Branches } from '../timing'
import { presetFor } from '../experiments'
import type { Trial } from '../timing.worker'
import { Panel, Plot, purple, mint, amber, Pick } from '../plots'
import { Modal } from '../ui'

type Props = { r: Run; analysis: Analysis; select: (step: number) => void }
export function Events({ r, analysis, select, open }: { open: () => void } & Props) {
  const { first, peak, ratios, event, jump, near, increases, alarm, predicted } = analysis
  const monitor = r.c.timing === 'Monitor'
  const cell = (label: string, t?: number, detail?: string) => (
    <button
      disabled={t == null || t > last(r)}
      onClick={() => t != null && select(t)}
      title={
        t == null ? 'No observation' : t > last(r) ? 'Beyond the recorded run' : 'Jump to step ' + t
      }
    >
      <span>{label}</span>
      <b>
        {t ?? '—'} {detail && <small>{detail}</small>}
      </b>
    </button>
  )
  return (
    <Panel
      title={monitor ? 'Spike timing' : 'Stability events'}
      info="Steps count completed updates. The first rise is the first loss at least 10% above its running minimum. A crossing uses the measured curvature and the rate of the next update. Click a step to inspect it."
      action={
        <button className="link" onClick={open}>
          {monitor ? 'Timing lab' : 'Explore'} <ArrowRight />
        </button>
      }
    >
      <div className="event-grid">
        {monitor ? cell('Alarm', alarm?.k) : cell('First ratio > 1', first)}
        {monitor
          ? cell('Forecast', predicted)
          : cell('Peak ratio', peak, peak == null ? undefined : fmt(ratios[peak], 2) + '×')}
        {cell('First 10% rise', event)}
        {cell('Largest jump', jump)}
      </div>
      <p className="event-foot">
        {monitor
          ? alarm
            ? predicted == null
              ? 'No rise forecast within 32 updates'
              : analysis.error == null
                ? 'Check the 32-step window'
                : 'Forecast − observed · ' + signed(analysis.error) + ' steps'
            : event == null
              ? 'No alarm through step ' + last(r)
              : 'First rise before an alarm'
          : (near == null ? 'No probes' : (near * 100).toFixed(0) + '% of probes near 1') +
            ' · ' +
            increases +
            ' uphill steps'}
      </p>
    </Panel>
  )
}
const signed = (x: number) => (x > 0 ? '+' + x : String(x))
const requestName = (shift: Request) => (typeof shift === 'string' ? shift : signed(shift) + ' steps')

function EdgeGuide({ r, analysis, select, t, close }: Props & { t: number; close: () => void }) {
  const { first, ratios, peak, event, jump } = analysis
  const probe = r.rows.findLast((row) => row.t <= t && ratios[row.t] != null)
  const [scale, set] = useState(1)
  const c = configAt(r, probe?.t ?? t)
  const eta = lrAt(c, probe?.t ?? t) * scale
  const beta = c.momentum
  const sharp = probe?.lambda
  return (
    <Modal name="Explore the edge of stability" wide close={close}>
      <div className="dialog-body study-body">
        <h3>Follow a single direction</h3>
        <p>
          Near a fixed point on a quadratic loss, one gradient step multiplies a displacement along a
          Hessian eigenvector by <b>1 − ηλ</b>. When ηλ exceeds 2 it changes sign and grows. The loss may
          still fall while other directions improve.
        </p>
        {beta > 0 && (
          <p>
            With velocity momentum β, the recurrence is uₜ₊₁ = (1 + β − ηλ)uₜ − βuₜ₋₁. Its negative root
            reaches −1 at ηλ = 2(1 + β).
          </p>
        )}
        {sharp != null && (
          <div className="guide-rate">
            <label>
              Hypothetical rate at probe {probe!.t}
              <b>
                {fmt(eta)} · {scale.toFixed(2)}×
              </b>
              <input
                type="range"
                min=".1"
                max="3"
                step=".05"
                value={scale}
                onChange={(e) => set(+e.target.value)}
              />
            </label>
            <div className="lab-numbers">
              <span>
                λmax<b>{fmt(sharp)}</b>
              </span>
              <span>
                Local limit<b>{fmt((2 * (1 + beta)) / eta)}</b>
              </span>
              <span>
                Edge ratio<b>{fmt((eta * sharp) / (2 * (1 + beta)))}</b>
              </span>
              {!beta && (
                <span>
                  Multiplier<b>{fmt(1 - eta * sharp)}</b>
                </span>
              )}
            </div>
          </div>
        )}
        <p>
          The slider holds the measured curvature fixed. Jump to a step and press F to test an actual
          change in learning rate.
        </p>
        <div className="guide-jumps">
          {[
            ['First ratio > 1', first],
            ['First 10% rise', event],
            ['Steepest rise', jump],
            ['Peak ratio', peak],
          ].map(([name, step]) => (
            <button
              key={name}
              className="secondary"
              disabled={step == null}
              onClick={() => select(Number(step))}
            >
              {name} · {step ?? '—'}
            </button>
          ))}
        </div>
        <p>
          Near the edge means a measured ratio from 0.9 to 1.1. The chart uses the rate at each update
          and omits the terminal state. Finer probes resolve short excursions. Check Lanczos residuals
          for unreliable estimates.
        </p>
        <p>
          For varying batches, changing rates, rounded updates or subset Hessians, this line is a local
          reference. It cannot establish stability for the whole trajectory.
        </p>
      </div>
    </Modal>
  )
}

export function StudyDialog({
  r,
  analysis,
  select,
  t,
  close,
}: Props & { t: number; close: () => void }) {
  function jump(step: number) {
    select(step)
    close()
  }
  return r.c.timing === 'Monitor' ? (
    <TimingLab r={r} analysis={analysis} select={jump} close={close} />
  ) : (
    <EdgeGuide r={r} analysis={analysis} select={jump} t={t} close={close} />
  )
}

function TimingLab({ r, analysis, select, close }: Props & { close: () => void }) {
  const { alarm: a, predicted, event } = analysis
  const lab = presetFor(r.c)?.lab
  const initial = lab === 'Cancellation' ? cancellation : methods[0]
  const [method, choose] = useState(initial)
  const [threshold, setThreshold] = useState('10%')
  const [noise, mix] = useState('0')
  const [trial, start] = useState<Trial>()
  const [results, finish] = useState<Branches>()
  const [error, fail] = useState('')
  const [shift, focus] = useState<Request>(initial === cancellation ? 'Cancel' : 4)
  const [offset, seek] = useState(a?.changing.offset ?? 0)
  const [hover, point] = useState<number>()
  const at = r.states.find((s) => s.t === a?.k && s.direction)
  const config = configAt(r, a?.k ?? 0)
  const active = results?.find((row) => row.shift === shift)
  const baseline = results?.[0]
  // Re-score saved losses without changing the detector, dose, or noise draws.
  const scored = useMemo(
    () =>
      results?.map((row) => {
        const offset = row.losses && crossing(row.losses, a?.minimum, parseInt(threshold))
        return {
          ...row,
          offset,
          score: offset ?? (row.losses?.length === horizon + 1 ? horizon + 1 : undefined),
        }
      }),
    [results, threshold, a],
  )
  useEffect(() => {
    if (!trial) return
    const worker = new Worker(new URL('../timing.worker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data }) => {
      finish(data.results)
      fail(data.error ?? '')
      start(undefined)
    }
    worker.onerror = (e) => {
      fail(e.message)
      start(undefined)
    }
    worker.postMessage(trial)
    return () => worker.terminate()
  }, [trial])
  function clear() {
    start(undefined)
    finish(undefined)
    fail('')
  }
  const series = useMemo(() => {
    if (!a) return []
    const series = [
      {
        name: 'Forecast',
        ys: a.changing.values.slice(0, (a.changing.offset ?? horizon) + 1),
        color: amber,
        dash: true,
      },
    ]
    if (baseline?.losses)
      series.push({ name: 'Untreated', ys: baseline.losses, color: mint, dash: false })
    else {
      const observed = r.rows.slice(a.k, a.k + horizon + 1).map((row) => row.loss)
      series.push({ name: 'Observed', ys: observed, color: mint, dash: false })
      series.push({
        name: 'Constant',
        ys: a.constant.values.slice(0, (a.constant.offset ?? horizon) + 1),
        color: purple,
        dash: true,
      })
    }
    if (active?.losses)
      series.push({ name: requestName(shift), ys: active.losses, color: purple, dash: false })
    return series
  }, [a, baseline, active, shift, r.rows, r.rows.length])
  return (
    <Modal name="Spike timing lab" wide close={close}>
      <div className="dialog-body study-body timing-lab">
        <p>
          Predict the first training loss ≥ 1.10 × its running minimum on {config.size} fixed examples.
          The forecast uses loss through K and updates through K − 1. Compare each edit with an untreated
          run from the same checkpoint.
        </p>
        {!a ? (
          <p>
            {event != null
              ? 'Loss rose at step ' + event + ' before the detector fired.'
              : 'No alarm through step ' + last(r) + '.'}{' '}
            Monitoring begins at step 12. Try a different rate or seed.
          </p>
        ) : (
          <>
            <div className="lab-numbers">
              {[
                ['Alarm K', a.k],
                ['Changing gain', predicted],
                ['Constant gain', a.constant.offset == null ? undefined : a.k + a.constant.offset],
                ['Observed', event],
              ].map(([name, x]) => (
                <button
                  key={name}
                  disabled={x == null || Number(x) > last(r)}
                  onClick={() => select(Number(x))}
                >
                  {name}
                  <b>{x ?? '—'}</b>
                </button>
              ))}
            </div>
            <div className="lab-options">
              <label>
                Intervention{' '}
                <Pick
                  label="Intervention"
                  options={methods}
                  value={method}
                  set={(v) => {
                    clear()
                    focus(v === cancellation ? 'Cancel' : 4)
                    choose(v)
                  }}
                />
              </label>
              {imageSources[config.dataset] && config.size <= 4060 && (
                <label>
                  Row mix α{' '}
                  <Pick
                    label="Row mix"
                    value={noise}
                    set={(v) => {
                      clear()
                      mix(v)
                    }}
                    options={['0', '0.001', '0.01', '0.1', '0.5', '1']}
                  />
                </label>
              )}
              <button
                disabled={!at || !!trial || (!predicted && method !== cancellation)}
                className="primary"
                onClick={() => {
                  if (at) {
                    clear()
                    start({ c: config, at, alarm: a, method, alpha: Number(noise) })
                  }
                }}
              >
                <Play />
                {trial ? 'Testing…' : method === cancellation ? 'Test controls' : 'Test shifts'}
              </button>
              {results && (
                <button
                  title="Export timing results"
                  className="icon"
                  onClick={() =>
                    download(
                      'timing.json',
                      JSON.stringify(
                        { config, alarm: a, method, alpha: Number(noise), threshold, results: scored },
                        null,
                        2,
                      ),
                    )
                  }
                >
                  <Download />
                </button>
              )}
            </div>
            {method === cancellation && (
              <p>
                Cancel subtracts A times the estimated direction at K. Half step halves only the next
                learning rate. Compare the timing and peak of each rise.
              </p>
            )}
            {lab === 'Row mix' && (
              <p>
                Vary α from 0 to 1. Each update mixes that fraction of one row’s gradient with a fresh
                example. All branches share the same draws.
              </p>
            )}
            {error && <p role="alert">{error}</p>}
            {!at && <p>Replay this configuration to capture the alarm state.</p>}
            {predicted == null && (
              <p>
                No finite target within the 32-step forecast horizon. A timing edit needs a predicted
                crossing. You can still test cancellation.
              </p>
            )}
            <Plot
              fitY
              title="Loss after alarm"
              info="The horizontal axis is updates after K. Dashed predictions stop at the first predicted rise. Select a row below to change the displayed intervention."
              series={series}
              steps={horizon}
              t={offset}
              select={seek}
              hover={hover}
              onHover={point}
            />
            {scored && (
              <>
                <div className="rescore">
                  <label>
                    Rise after K{' '}
                    <Pick
                      label="Rise threshold"
                      options={['5%', '10%', '20%']}
                      value={threshold}
                      set={setThreshold}
                    />
                  </label>
                  <span>Reuses these branches. The forecast stays at 10%.</span>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Request</th>
                        <th>Rise step</th>
                        <th>Actual shift</th>
                        <th>Edit norm</th>
                        <th>Peak loss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {scored.map((row) => {
                        const achieved =
                          row.offset != null && scored[0].offset != null
                            ? row.offset - scored[0].offset
                            : undefined
                        return (
                          <tr key={row.shift} className={row.shift === shift ? 'selected' : ''}>
                            <td>
                              {row.shift ? (
                                <button
                                  className="link"
                                  onClick={() => focus(row.shift)}
                                  disabled={!row.losses}
                                >
                                  {requestName(row.shift)}
                                </button>
                              ) : (
                                'Untreated'
                              )}
                            </td>
                            <td>
                              {!row.losses
                                ? 'N/A'
                                : row.offset == null
                                  ? row.losses.length <= horizon
                                    ? 'Diverged'
                                    : 'No hit'
                                  : row.offset + a.k}
                            </td>
                            <td className={achieved === row.shift && row.shift ? 'exact' : ''}>
                              {achieved == null ? '—' : signed(achieved)}
                            </td>
                            <td>{fmt(row.norm, 5)}</td>
                            <td>{fmt(row.peak)}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
                <p>
                  Peak and rise use offsets 0–32. No hit means no crossing in this window. N/A means the
                  target is at or before K. Actual shifts use the paired baseline.
                </p>
              </>
            )}
            <details>
              <summary>How the forecast and edit work</summary>
              <p>
                Use the last four updates to estimate q = (uₖ₋₁ − 3uₖ₋₂ + 3uₖ₋₃ − uₖ₋₄)/16. The alarm
                requires growth r &gt; 1.08, adjacent cosines below −0.85 and −0.50, and an implied loss
                fraction between 10⁻⁷ and 10⁻².
              </p>
              <p>
                At K = {a.k}, r = {fmt(a.r)}, amplitude A = {fmt(a.a, 6)}, g = {fmt(a.g)}, b = {fmt(a.b)}
                . Growth G(j) = jg + bj(j + 1)/2. The changing-gain model adds the growing mode to a
                locally exponential background. Constant gain omits the acceleration correction.
              </p>
              <p>
                The strongest coordinate is {a.tensor}[{a.local}], with loading {fmt(a.loading)}. The
                standard edit adds A(exp(G(τ) − G(τ + Δ)) − 1) divided by this loading once at K. Dense
                spreads the same projection along q. The matched control targets a median-loading
                coordinate in the same tensor. Current and fixed gain use r⁻Δ and 1.5⁻Δ.
              </p>
              {imageSources[config.dataset] && (
                <p>
                  At α &gt; 0 each update mixes one training row’s gradient with a fresh row from 40
                  unused training examples. The fixed batch supplies the measured loss. All branches
                  share the same draws.
                </p>
              )}
            </details>
          </>
        )}
      </div>
    </Modal>
  )
}
