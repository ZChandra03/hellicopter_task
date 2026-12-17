# Self-supervised next-sample prediction, σ = 1 (direction 2 of LIT_NOTES.md)

Code:
- Objectives `nextev` and `nextpred` in `src/helitask/objectives.py`; the loss
  is applied in `src/helitask/train.py`.
- Training: `scripts/train_one.py --objective nextev|nextpred`.
- Analysis: `scripts/analyze_nextev.py --objective ...`.
- Results per variant: `nextev/RESULTS_auto.md` and `nextpred/RESULTS_auto.md`,
  with `events.csv` and per-run CSVs.

Figures:
- `nextpred/nextev_learning.png`, also saved as
  `../../figures/fig10_selfsupervised_nextpred_sigma_1.*` (the main figure).
- The same for the `nextev` variant.

Runs: 3 architectures × 10 seeds per variant. The optimiser, data and
schedule are unchanged.

## Design
- **No labels.** The networks never see the latent state or the hazard.
- **Loss.** The report logit z, after each item k = 1..19, predicts the next
  sample. The loss is the negative log of the mixture density
  σ(z)·N(e_{k+1}; +1, σ) + σ(−z)·N(e_{k+1}; −1, σ).
- **Optimum.** The best z is the Bayesian predictive log-odds of the next
  state.
- **Two readout variants.**
  - `nextev`: the prediction is read at the step of item k.
  - `nextpred`: it is read at the last null step before item k+1, so the
    network has four null steps to process item k.
- **Main measures.**
  - Correlation of z with the Bayesian predictive log-odds.
  - Cross-validated hazard R² from the full state.
  - Two weights from regressing z on (1 − 2h)·llr_k (the newest sample) and
    (1 − 2h)·prior_k (older evidence after the hazard transform). This is a
    linearisation of the Bayesian predictive log-odds, with h the Bayesian
    hazard estimate. Both weights are divided by the Bayesian observer's own
    weights, so 1 means Bayes.
- **Why the retention ratio b/a is only secondary here.** On the plateau the
  weight on the newest sample is near 0, which makes the ratio unstable. Event
  times t_integrate, t_invert and t_gate are therefore not used here.

## Results
- **No hazard-blind stage.** The uniform prior on h is symmetric about 0.5, so
  a predictor that ignores hazard is worthless: its expected
  (1 − 2h)-weighted value is 0. The correlation of z with the newest sample's
  llr is ≈ 0 throughout training.
- **Hazard and hazard-transformed older evidence come first.**
  - Within 1–2.5 epochs, GRUs and LSTMs reach a plateau: correlation with
    Bayes 0.70–0.72, hazard R² ≈ 0.5, weight on older evidence 0.6–0.7 of
    Bayes.
  - Hazard decodability (R² > 0.5) and the older-evidence weight (> 0.5) cross
    their thresholds at the same time: lag 0.0 in both variants for GRU and
    LSTM, p ≥ 0.13.
- **The newest sample is weighted last.** On the plateau its weight is
  0.12–0.16 of Bayes in every architecture and variant. Then it jumps to
  0.95–1.07 in an abrupt transition:

  | | nextpred | nextev |
  |---|---|---|
  | GRU | epoch 6.5 | epoch 12.0 |
  | LSTM | epoch 6.5 | epoch 10.25 |
  | RNN | epoch 14.25 | epoch 23.0 |

  - This comes 4–9 epochs after hazard became decodable (10/10 seeds, p = 0.002
    for GRU and LSTM; RNN 9/10 and 10/10).
  - Correlation with Bayes reaches 0.85 at the same moment.
  - Hazard R² climbs across this transition: from 0.62–0.74 two epochs
    before it to 0.93–0.94 two epochs after (GRU and LSTM medians).
- **Final networks are near-Bayesian.**
  - GRU and LSTM: correlation 0.94–0.96 with the Bayesian predictive
    log-odds, hazard R² 0.95, and loss within 0.003 of the Bayes optimum
    (0.797 against 0.794; an uninformed predictor scores 0.831).
  - Vanilla RNNs are slower and stay further from Bayes: correlation 0.87–0.90,
    hazard R² 0.56–0.61, newest-sample weight 0.64–0.73.
  - In the vanilla RNN the older-evidence weight appears at epoch 0.5–0.75,
    long before hazard is linearly decodable (epoch 11–17.5). This is
    consistent with its nonlinear hazard code in the supervised networks.
- **The readout position changes the timing, not the order.** Reading out
  after four null steps (nextpred) roughly halves the plateau. The sequence is
  the same in both variants: hazard and older evidence first, then the newest
  sample.

## Interpretation
- **The hazard-blind stage of the supervised networks is not a fixed property
  of recurrent learning on this problem.** It appears when a hazard-blind
  solution is valuable under the objective. Reporting the current state
  rewards integrating evidence without hazard, because the last-evidence rule
  is nearly optimal. Predicting the next sample does not, because the
  direction of the prediction depends on whether hazard is above 0.5.
- **Under next-sample prediction the order reverses.** A volatility estimate
  comes first, used on the slowly integrated older evidence. The fast,
  hazard-dependent use of the newest sample comes last.
- **What is common to both objectives.** A plateau is followed by an abrupt
  transition, and the transition is where the last missing piece of the
  hazard × evidence interaction is added. In both objectives the order of
  stages follows what each piece is worth under the loss, as in accounts of
  staged learning in which the most useful component is learned first.
