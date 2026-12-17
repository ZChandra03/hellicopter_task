# Self-supervised next-sample prediction (`nextpred`) at σ = 2 and 3

Per-σ numbers are in `sigma_2/nextpred/RESULTS_auto.md` and
`sigma_3/nextpred/RESULTS_auto.md`, with figures `nextev_learning.png` and
`../figures/fig10_selfsupervised_nextpred_sigma_{2,3}.*`. Each σ has
3 architectures × 10 seeds. The design is as at σ = 1 (`sigma_1/RESULTS.md`).

## Weak learning signal
At high noise, next-sample prediction carries very little information.

| σ | best possible gain over the uninformed predictor (nats per item) | fit of the linearised Bayes prediction (R²) |
|---|---|---|
| 1 | 0.037 (0.831 → 0.794) | 0.92 |
| 2 | 0.0034 (0.5391 → 0.5357) | 0.72 |
| 3 | 0.0003 (0.3487 → 0.3484) | 0.50 |

The weights on the newest and the older evidence are measured against that
linearisation, so they are rough at σ = 2 and rougher still at σ = 3.

## σ = 2
- **GRU and LSTM.**
  - They again start without a hazard-blind stage.
  - Weight on hazard-transformed older evidence appears first, at epochs 3.5
    (GRU) and 5.0 (LSTM).
  - Linear hazard decodability follows 1.25–2.75 epochs later (10/10 and 9/10
    seeds; p = 0.004 and 0.025).
  - The newest sample stays under-weighted: 0.39 of Bayes in the GRU, which
    never crosses 0.5. In the LSTM it crosses 0.5 only at epoch 26.5.
  - Final correlation with the Bayesian prediction is 0.89, and hazard R² is
    0.63–0.68.
- **Vanilla RNN.** Hazard never becomes linearly decodable (R² 0.26), yet the
  prediction reaches a correlation of 0.85 with Bayes.

## σ = 3
- **GRU and LSTM.**
  - Final correlation with Bayes is 0.79–0.82, and hazard R² is 0.33–0.40.
  - The older-evidence weight reaches 0.5 of Bayes in all GRUs (epoch 8) but
    in only 2/10 LSTMs.
  - The newest-sample weight crosses 0.5 in 8/10 GRUs (epoch 12) and 7/10
    LSTMs.
- **Vanilla RNN.** It mostly fails: median correlation 0.51, hazard R² 0.09.

## Summary
- **No hazard-blind stage at any noise level.** Without labels, the first
  thing learned is always hazard-dependent prediction from older evidence.
- **The newest sample comes later or not at all.** At σ = 1 it joins in an
  abrupt transition. At higher noise it stays under-weighted.
- **The networks remain further from Bayes as noise rises.** This matches how
  little the optimal predictor gains over an uninformed one.
- **As in the supervised networks, a usable hazard signal need not be
  linearly decodable.** At σ = 2 the older-evidence weight (which requires the
  sign of 1 − 2h) appears before linear hazard decodability. In the vanilla
  RNN it appears without linear hazard decodability at all.
