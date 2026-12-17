# Slow modes of the heuristic vs the Bayesian network (sigma = 1)

Scripts: `scripts/extract_dynamics.py` (linearisation) and
`scripts/analyze_dynamics.py` (summary).

Outputs:

- `dynamics_all.csv`: every run and checkpoint (seeds 0–4; joint,
  lastev_joint and report; 23 checkpoints per run).
- `stage_table.csv` and `stage_summary.csv`: per-stage values and seed
  summaries.
- `aligned_dynamics_joint.png`: curves aligned to each run's transition.

## Method

I sample 200 empirical states right after evidence items 6–19 and compute the
Jacobian of one **zero-evidence cycle**: four null steps followed by one
evidence step with e = 0. This is the linearised map from one item to the
next.

- An eigenvalue with |λ| ≈ 1 is a direction that keeps its value across
  items: a slow mode, or approximate line attractor.
- |λ| ≪ 1 means the information is forgotten within a few items.

I also report the |cosine| between the slowest right eigenvector and three
directions: a ridge decoder of Bayes hazard, a decoder of belief, and the
report readout. For a random direction in this space, |cos| ≈ 0.05.

Values are medians over 5 seeds. "heur" is the heuristic stage defined as in
the state-space analysis; "final" is epoch 30. Paired Wilcoxon p is 0.0625,
the smallest possible with n = 5, whenever 5/5 seeds move the same way.

## Results

Slowest-mode statistics:

| arch / objective | \|λ1\| heur | \|λ1\| final | # \|λ\| > 0.9, final | cos(v1, hazard), heur → final | cos(v1, belief), heur → final |
|---|---|---|---|---|---|
| GRU joint | 0.78 | **1.00** | 1 | 0.36 → 0.47 | 0.30 → 0.16 |
| LSTM joint | 0.65 | **0.99** | 1 | 0.03 → 0.19 | 0.08 → 0.06 |
| RNN joint | 0.61 | **0.98** | 1 | 0.04 → 0.42 | 0.05 → 0.14 |
| GRU lastev_joint | 0.99 | 1.00 | 5 | 0.39 → 0.45 | 0.27 → 0.08 |
| LSTM lastev_joint | 0.53 | 0.98 | 1 | 0.03 → 0.13 | 0.15 → 0.03 |
| RNN lastev_joint | 0.43 | 1.04 | 1 | 0.10 → 0.47 | 0.57 → 0.13 |
| GRU report | 0.84 | 0.96 | 1 | 0.10 → 0.23 | 0.31 → 0.18 |
| LSTM report | 0.63 | 0.76 | **0** | 0.02 → 0.07 | |
| RNN report | 0.61 | 0.63 | **0** | 0.04 → 0.03 | |

**Heuristic stage: nothing persists from item to item.**

- Every cycle eigenvalue has |λ| ≤ 0.8, and none exceeds 0.9 in any joint
  run.
- Information older than a couple of items decays, which is what a
  last-evidence strategy needs. There is no line attractor for belief.

**Bayesian stage: exactly one marginal mode.**

- Each joint network develops exactly one eigenvalue at |λ| ≈ 1 (5/5 seeds,
  all three architectures).
- That mode lines up with the **hazard** decoder far more than with the
  belief decoder: 0.47 vs 0.16 (GRU), 0.42 vs 0.14 (RNN).
- So the slow direction is a memory of the trial's volatility, built up
  across items.
- Belief stays a fast variable, because it is meant to be overwritten or
  inverted at each item according to hazard. That is the gating.
- The second eigenvalue stays well below 1 (0.58–0.86).

**Timing.** In the GRU the slow mode reaches |λ| = 1 within about 0.5 epoch of
the hazard-accuracy t50 (see `aligned_dynamics_joint.png`). The RNN and LSTM
approach 1 more gradually over the following epochs. The slow mode therefore
belongs to the "promotion" phase, not the later gating phase.

**A slow mode is necessary but not sufficient for a Bayesian report.**

- `lastev_joint` networks also develop the hazard slow mode (the GRU develops
  several), yet their report never gates.
- Report-only GRUs develop it as well (|λ| 0.96).
- The report-only RNN, which never learns hazard or gating, develops none.

**Exception: the report-only LSTM.** It reaches a gating index of 0.49 with no
slow mode (|λ1| = 0.76 per item). Its hazard-dependent behaviour must
therefore rest on a leaky estimate of recent volatility, not on a
trial-long memory. This fits its lower hazard decodability (R² 0.47).

## Caveats

- The decoder directions come from ridge regression, so |cos| understates the
  true alignment. Compare the values with each other, not with 1.
- The Jacobian is taken at e = 0. The hazard update is driven by evidence
  sign changes, which this linearisation does not capture.
- With 5 seeds, p cannot go below 0.0625. Extending to 10 seeds would take
  about 1 GPU-hour.
