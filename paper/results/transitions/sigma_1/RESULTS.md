# Transition timing across seeds, sigma = 1

> **Framing (2026-12-17).** The headline is now "hazard-blind integration →
> hazard-gated inference". The prior weight b/a used below cannot separate
> gating from fixed-leak integration: a leaky integrator with leak 0.6 scores
> 0.73. At σ = 1 the conclusions below still hold, because the stage-1 GRU and
> LSTM are close to pure last evidence. For gating onset measured by negative
> top-quartile retention, see `../../stage_order/`. There, at σ = 1, the
> inversion follows hazard decodability (R² > 0.5) by 2.5 epochs in the GRU,
> 4.25 in the RNN and 2.25 in the LSTM (10/10, 10/10 and 9/10 seeds).
> The RNN's early prior weight of about 0.2 is fixed-leak integration.


Data: 120 runs (3 architectures Ã— 4 objectives Ã— 10 seeds), 30 epochs, 208
checkpoints each, evaluated on the 1,500 sigma_1 validation trials.
Code: `scripts/extract_features.py` (per-checkpoint features), then
`scripts/analyze_transitions.py`. Tables: `transition_times.csv` (per run Ã—
metric), `transition_summary.csv`, `lead_lag.csv`. Figures: `curves_<arch>.png`
and `aligned_joint.png`.

Numbers are given as median [IQR] over 10 seeds. Lags are paired
within-run differences of the half-way time t50, with a bootstrap 95% CI of
the median and a Wilcoxon signed-rank p (n = 10, so the smallest possible p
is 0.002).

## Metrics

* **Hazard-head accuracy**: accuracy of the hazard head (h â‰¥ 0.5).
* **Hazard decodability**: cross-validated ridge RÂ² of the Bayesian hazard
  mean, decoded from the hidden state after the last item. It does not depend
  on any head, so it applies to every objective.
* **Report prior weight b/a**: fit the final report logit as
  `z â‰ˆ aÂ·llr(e_K) + bÂ·prior_K`. Here `prior_K` is the Bayesian observer's
  predictive log-odds before the last item, so the exact Bayesian log-odds
  equal `llr + prior`. The ratio b/a is 0 for the last-evidence heuristic and
  1 for the Bayesian observer. A monotone rescaling of the logit does not
  change it.
* **Conflict accuracy**: report accuracy on trials where the sign of the last
  item disagrees with the true final state.
* **PR**: participation ratio of the hidden states at the 20 evidence steps.
* **Transition times**: t20, t50 and t80 are the first epochs (after the
  pre-transition minimum) at which the smoothed curve stays above 20%, 50% and
  80% of the way from that minimum to the late plateau.

## Main results

1. **Joint training always goes through two stages, in every architecture.**
   Within the first epoch the networks settle on a last-evidence report. The
   GRU's report prior weight is 0.00 at epoch 1 in all seeds, and conflict
   accuracy is 0.07. Several epochs later they switch to a Bayesian-like
   report.

   | | GRU | LSTM | RNN |
   |---|---|---|---|
   | final prior weight | 0.78 [0.77â€“0.79] | 0.84 [0.82â€“0.86] | 0.69 [0.68â€“0.69] |
   | final conflict accuracy | 0.31 | 0.31 | 0.32 |

   For reference, on these validation trials the Bayesian observer has conflict
   accuracy 0.33 (254 conflict trials), report accuracy 0.863 and hazard
   accuracy 0.821. Last evidence has report accuracy 0.831. The networks end
   close to the ideal observer: hazard accuracy 0.82, conflict accuracy
   0.31–0.32.

2. **The hazard transition and the expansion in dimension happen together.**
   PR rises from about 1.2â€“2 to 3â€“4 at the same moment hazard-head accuracy
   rises.

   | | GRU | LSTM | RNN |
   |---|---|---|---|
   | t50 of PR minus t50 of hazard accuracy | âˆ’0.1 [CI âˆ’0.3, âˆ’0.1] (p = 0.02) | âˆ’0.45 [âˆ’0.8, âˆ’0.2] (p = 0.002) | âˆ’0.2 [âˆ’0.3, âˆ’0.1] (p = 0.03) |
   | t50 of hazard accuracy | 7.55 [7.1â€“7.8] | 3.6 [3.5â€“4.2] | 7.2 [6.1â€“7.6] |

   The dimension rise slightly leads the behavioural rise, by less than half an
   epoch.

3. **The switch to a Bayesian report comes after the hazard transition, in
   10/10 seeds in every architecture.**

   | lag of prior-weight t50 behind hazard-accuracy t50 (epochs) | GRU | LSTM | RNN |
   |---|---|---|---|
   | median [CI] | +1.7 [1.4, 2.2] | +1.55 [1.25, 2.0] | +0.9 [0.1, 1.1] |
   | seeds lagging, Wilcoxon p | 10/10, p = 0.002 | 10/10, p = 0.002 | 8/10, p = 0.012 |

   Relative to the PR expansion, the prior weight lags by 2.0 epochs (GRU) and
   2.1 epochs (LSTM), 10/10 seeds each. Order of events: **hazard
   representation and new dimension â†’ hazard behaviour â†’ Bayesian use of
   history in the report.**

4. **A hazard signal can be decoded before the hazard head uses it.** At
   onset (t20), hazard decodability leads hazard-head accuracy by:
   - GRU: 2.2 epochs
   - LSTM: 1.0 epoch
   - RNN: 2.3 epochs

   This holds in 10/10 seeds for each, p = 0.002. A weak, low-variance trace
   of volatility therefore builds up during the heuristic plateau. In the GRU,
   decodable RÂ² goes from 0.02 at init to about 0.3 before the transition.

5. **Report-only training does leave the heuristic in the GRU and LSTM, but
   later and less completely. The vanilla RNN does not leave it.**

   | report-only | GRU | LSTM | RNN |
   |---|---|---|---|
   | prior-weight t50 | 13.05 [12.75â€“13.98] | 11.45 [9.6â€“11.9] | â€” |
   | final prior weight | 0.65 [0.64â€“0.68] | 0.55 [0.50â€“0.62] | 0.25 [0.24â€“0.28] |
   | final hazard decodability | 0.85 | 0.72 | 0.26 |

   - Joint training reaches the switch earlier: prior-weight t50 is 9.15 for
     the GRU and 5.5 for the LSTM.
   - Without any hazard supervision, a hazard representation still emerges,
     and it precedes the report switch by 1.65 epochs in the GRU (10/10
     seeds, p = 0.002) and 2.2 epochs in the LSTM (8/10, p = 0.02). A hazard
     estimate therefore seems to be the route to a Bayesian report, not just a
     side effect of the hazard loss.
   - The vanilla RNN never forms a hazard representation under report-only
     training.

6. **`lastev_joint` (a report trained on the heuristic target) separates
   hazard learning from Bayesian report.** Hazard is learned as well as under
   joint training (0.82). Hazard decodability rises to about 0.95 in the GRU,
   and PR at the final step rises. The report stays heuristic: prior weight
   0.04 (GRU), 0.08 (LSTM), 0.04 (RNN). Learning hazard and expanding the
   dimension are therefore not enough on their own. The report has to be
   trained on the true state before the network routes the hazard estimate
   into the report. In the GRU, PR over all evidence steps does not expand
   (1.75 vs 2.95 under joint). The extra dimension is used mainly at the end
   of the trial, where the hazard head reads it.

7. **Hazard-only training.**
   - The GRU shows a two-step hazard curve: a plateau near 0.62 from about
     epoch 2.5 to 6, then 0.82 (see `curves_gru.png`). That suggests an
     intermediate strategy, perhaps counting sign changes; still to test.
   - The LSTM is less reliable: 8/10 seeds transition, 2/10 never do, and the
     transition time is spread from 4.6 to 23 epochs.
   - **The vanilla RNN never learns hazard alone (0/10, accuracy 0.51), but
     learns it in 10/10 seeds when trained jointly with the report.** The
     report task acts as scaffolding for hazard learning.

8. **The vanilla RNN's heuristic stage is not pure last evidence.** At epoch 1
   its prior weight is already 0.11 (joint) and 0.33 (report-only), and its
   conflict accuracy is 0.14â€“0.28. This looks like a leaky integrator, which
   sits between the last-evidence heuristic and the Bayesian observer.

## Caveats

* t20 and t50 depend on the smoothing and plateau definitions. The lead and lag
  conclusions above hold for both t20 and t50, except that the GRU
  PR-versus-hazard ordering is within one checkpoint, so treat it as
  "simultaneous".
* Prior weight is measured from behaviour. The state-space analysis
  (`../../statespace/`) tests the mechanism, namely hazard gating of the
  carried-over belief.
* sigma 2 and 3 are not analysed yet.
