# Stage order per run (sigma 1-3)

Script: `scripts/analyze_stage_order.py --sigmas 1 2 3 --objective joint report lastev_joint`.
Figure: `results/figures/fig3_stage_order.png`.

Events per run (first of 2 consecutive checkpoints):

- t_integrate: q1 retention > 0.1 (any carry-over of belief).
- t_hazard: hazard R² (full state) > 0.5.
- t_invert: q4 retention < −0.2 (hazard-gated inversion; no hazard-blind
  integrator can produce it).

## Joint objective, medians (epochs)

| σ | arch | t_integrate | t_hazard | t_invert | invert − integrate (seeds > 0, p) |
|---|---|---|---|---|---|
| 1 | GRU | 8.25 | 7.5 | 10.0 | +1.75 (10/10, 0.002) |
| 1 | LSTM | 5.0 | 3.5 | 5.5 | +0.75 (7/10, 0.15) |
| 1 | RNN | 6.5 | 7.25 | 11.5 | +4.5 (10/10, 0.002) |
| 2 | GRU | 4.75 | 9.75 | 9.5 | +4.5 (10/10, 0.002) |
| 2 | LSTM | 4.25 | 9.75 | 6.75 | +2.0 (8/10, 0.014) |
| 2 | RNN | 3.25 | 23 (5/10) | 21 (8/10) | +17.5 (8/8, 0.008) |
| 3 | GRU | 13.25 | never | 21 (5/10) | +6.0 |
| 3 | LSTM | 14.25 (8/10) | never | 27 (3/10) | +12 |
| 3 | RNN | 13.5 (2/10) | never | 29 (1/10) | – |

## Reading

- **σ = 1.** Carry-over and gating arrive almost together. GRU/LSTM go from the
  last-evidence rule nearly straight to gating, just after hazard becomes
  decodable. The hazard-blind stage is the last-evidence rule.
- **σ = 2.** Hazard-blind carry-over begins 2–17 epochs before gated inversion
  in every architecture: a distinct leaky-integrator stage. In GRU and LSTM,
  inversion can come before hazard is decodable at R² > 0.5 (the threshold is
  strict at this noise level; the partial hazard signal suffices to gate).
- **σ = 3.** Hazard is never decodable above 0.5 (final full-state R² GRU 0.31,
  LSTM 0.26, RNN 0.04) and the hazard head stays at chance. Networks still
  integrate (q1 > 0.1 from about epoch 13) and half of GRUs reach q4 < −0.2
  late in training; final median q4 is −0.16 (GRU, LSTM) and −0.11 (RNN)
  against Bayes −0.24 at this noise level. Networks under-gate at σ = 3,
  mostly by retaining too little at low hazard (GRU q1 +0.11 vs Bayes +0.40);
  see `results/overgating/RESULTS.md`.
- **Report-only** follows the same order where it gates at all; `lastev_joint`
  never integrates or inverts at any σ.

## Stricter gating event (added after the robustness sweep)

`t_gate` requires q4 < −0.2 **and** q1 > 0.05. This excludes a uniform
negative carry-over transient seen in lr 1e-4 vanilla RNNs.

- **σ = 1.** `t_gate` equals `t_invert` in all 30 joint runs, and hazard
  becomes decodable before or at gating in 30/30 runs. Under the old
  definition the LSTM count was 9/10.
- **σ = 2.**
  - Gating precedes R² > 0.5 in about half of GRU runs (5/10 hazard first)
    and most LSTM runs (2/10 hazard first). At this noise level the hazard
    signal is partial when gating starts.
  - RNN: 6/10 runs gate; in all 5 with both events, hazard comes first.
- **σ = 3.** 2/10 GRU, 2/10 LSTM and 0/10 RNN runs meet the stricter
  criterion.

## Threshold sensitivity

Script: `scripts/threshold_sensitivity.py`. Output:
`threshold_sensitivity.csv` and `_summary.csv`.

Grid, joint objective, 60 combinations:

- q1 threshold for `t_integrate`: {0.05, 0.10, 0.15};
- hazard R² threshold: {0.3, 0.4, 0.5, 0.6, 0.7};
- q4 threshold for `t_gate`: {−0.10, −0.15, −0.20, −0.25}, always together
  with q1 > 0.05.

### Hazard decodable before gating

- **σ = 1, GRU:** holds for every combination (1.0).
- **σ = 1, LSTM:** 1.0, except at the laxest gating thresholds combined with
  the strictest hazard thresholds (≥ 0.8).
- **σ = 1, vanilla RNN:** 1.0 for q4 ≤ −0.20. With laxer gating thresholds
  the fraction falls (to 0.0–0.7 at q4 −0.10). This is because RNNs show weak
  hazard-dependent retention (q4 ≈ −0.1 with q1 > 0.05) early, while full-state
  hazard R² is still low. Weak gating therefore starts with a weak hazard
  signal. Strong gating comes only after hazard is well represented.
- **σ = 2: not robust.** GRU 0.5 and LSTM 0.2 at the default thresholds. The
  fraction rises to 0.8–1.0 only with a lax hazard threshold (0.3) and a strict
  gating threshold (−0.25). At σ = 2, gating starts while hazard is only partly
  decodable (R² 0.3–0.5).

### Integration before gating

This is the hazard-blind integration stage.

- **σ = 2:** robust for q4 ≤ −0.15 and q1 thresholds ≤ 0.10: fraction 0.8–1.0
  in all architectures. It weakens only when gating is lax (−0.10) and
  integration strict (q1 > 0.15).
- **σ = 1:** robust for GRU and RNN at q4 ≤ −0.20 (≥ 0.7–1.0). For LSTMs it
  depends on the thresholds (0.3–1.0), because at σ = 1 they carry over belief
  and gate almost at once.

### What survives

- In all architectures at σ = 1 and 2, strong gating (q4 ≤ −0.20) comes
  after hazard-blind carry-over.
- At σ = 1, strong gating also comes after hazard becomes decodable.
- At σ = 2 the hazard representation and gating grow together. "Hazard
  first" should not be claimed there.
