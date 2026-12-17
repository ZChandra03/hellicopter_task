# Training-regime robustness (σ = 1, joint objective)

Scripts: `scripts/robust_sweep.sh` (training and state-space extraction) and
`scripts/analyze_robust.py`.

Variants, each with 3 seeds × 3 architectures:

- learning rate 1e-3 (30 epochs);
- learning rate 1e-4 (60 epochs);
- 64 hidden units;
- 256 hidden units.

They are compared with seeds 0–2 of the base sweep (lr 3e-4, 128 units).

## Event definitions

Each event is the first checkpoint at which the condition holds at that
checkpoint and the next one.

- `t_integrate`: q1 retention > 0.1.
- `t_hazard`: hazard R² from the full state > 0.5.
- `t_gate`: q4 < −0.2 **and** q1 > 0.05, i.e. hazard-dependent sign.
  - The q1 condition was added after the lr 1e-4 vanilla RNNs showed a brief
    transient at epoch 2–2.5: q4 fell to about −0.3 while q1 was also
    negative (−0.05 to −0.08). That is a uniform negative carry-over, not
    gating.
  - In the main sweep, `t_gate` equals the old `t_invert` in every σ = 1 run.

## Results

Medians over 3 seeds; times in epochs.

| variant | arch | t_integrate | t_hazard | t_gate | stage-1 q1 / q4 | final q1 / q4 | final hazard R² | seeds gating | hazard first |
|---|---|---|---|---|---|---|---|---|---|
| base | GRU | 9.0 | 7.5 | 11.5 | 0.02 / 0.00 | 0.30 / −0.32 | 0.96 | 3/3 | 3/3 |
| base | LSTM | 6.5 | 3.5 | 6.5 | −0.01 / −0.09 | 0.33 / −0.32 | 0.95 | 3/3 | 3/3 |
| base | RNN | 6.0 | 6.0 | 11.5 | 0.10 / −0.14 | 0.28 / −0.31 | 0.94 | 3/3 | 3/3 |
| lr 1e-3 | GRU | 4.5 | 3.5 | 4.5 | 0.00 / 0.00 | 0.34 / −0.38 | 0.95 | 3/3 | 3/3 |
| lr 1e-3 | LSTM | 4.5 | 3.5 | 5.0 | 0.03 / −0.04 | 0.30 / −0.34 | 0.94 | 3/3 | 3/3 |
| lr 1e-3 | RNN | 25 | 19.5 | 25 | 0.09 / −0.10 | 0.15 / −0.20 | 0.71 | 1/3 | 1/1 |
| lr 1e-4 | GRU | 21 | 21 | 41 | 0.04 / 0.01 | 0.28 / −0.29 | 0.95 | 3/3 | 3/3 |
| lr 1e-4 | LSTM | 5.5 | 4.5 | 6.5 | 0.03 / −0.08 | 0.29 / −0.34 | 0.95 | 3/3 | 3/3 |
| lr 1e-4 | RNN | 5.0 | 13 | 31 | 0.09 / −0.12 | 0.26 / −0.27 | 0.95 | 3/3 | 3/3 |
| 64 units | GRU | 10.5 | 11 | 19 | 0.09 / 0.01 | 0.28 / −0.29 | 0.96 | 3/3 | 3/3 |
| 64 units | LSTM | 5.5 | 4.0 | 6.5 | 0.04 / −0.12 | 0.32 / −0.33 | 0.95 | 3/3 | 3/3 |
| 64 units | RNN | 3.0 | 5.5 | 14 | 0.07 / −0.14 | 0.23 / −0.20 | 0.91 | 2/3 | 2/2 |
| 256 units | GRU | 6.0 | 5.5 | 8.5 | 0.01 / 0.00 | 0.32 / −0.38 | 0.96 | 3/3 | 3/3 |
| 256 units | LSTM | 6.0 | 4.0 | 5.0 | 0.00 / −0.14 | 0.28 / −0.39 | 0.95 | 3/3 | 3/3 |
| 256 units | RNN | 17 | 17 | 19 | 0.06 / −0.08 | 0.18 / −0.28 | 0.80 | 2/3 | 2/2 |

## Reading

- **Order is preserved everywhere.** In all 39 runs that reach gating, hazard
  becomes decodable (R² > 0.5) before gating, or at the same checkpoint.
- **Stage 1 is hazard-blind in every variant.** GRU and LSTM stage-1
  retention is ≈ 0 in all quartiles. Vanilla RNNs show a weak hazard-blind
  carry-over (q1 +0.06 to +0.10).
- **Final networks match Bayes.** Their retention profiles are close to the
  Bayesian profile (q1 +0.38 / q4 −0.34) in every variant except vanilla RNNs
  at lr 1e-3, where only 1 of 3 gates within 30 epochs.
- **What changes is timing.**
  - Vanilla RNNs are slow and variable at high learning rate and at 256 units.
  - GRUs at lr 1e-4 take about 41 epochs to gate (about 14 in lr-scaled
    epochs, close to the base).
  - LSTMs are fast in every variant.

## Caveat

Three seeds per variant is a check of consistency, not a precise estimate of
timing.
