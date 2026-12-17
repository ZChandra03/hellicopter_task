# Hazard-blind pre-training: 10 seeds, σ = 1 and 2

This document supersedes `sigma_1/RESULTS.md`, the 5-seed pilot.
- **Per-σ tables:** `sigma_{1,2}/RESULTS_auto.md`, with paired statistics in
  `paired_stats.csv`.
- **Figures:** `../figures/fig11_pretrain_sigma_{1,2}.*`.
- **Scripts:** `train.py` (options `pre_task`, `pre_epochs`; launcher
  `scripts/train_one.py --pre-task --pre-epochs`) and
  `scripts/analyze_pretrain.py --sigma S --seeds 0 … 9`.

## Design

- **Runs.** Joint objective. Seeds 0–9 share initial weights and data order
  with the baseline joint runs.
- **Pre-tasks.** 5 or 15 epochs of report-only training before the switch:
  - "lastev": report sign(e_K) on all trials;
  - "lowh": report s_K on trials with hazard < 0.2.
- **Switch.** The Adam optimiser is reset at the switch.
- **Statistics.** Δ is paired against the same-seed baseline. We report the
  median, a 95% bootstrap CI and the counts earlier/later/tied. The test is a
  Wilcoxon signed-rank test, Holm-corrected over the 4 conditions per
  (architecture, event).
- **Runs that never gate.** They are censored at 31 epochs, so Δ is a lower
  bound.

## Δ gating onset (epochs) vs own baseline: median [95% CI], earlier/later, Holm p

| | GRU | LSTM | RNN |
|---|---|---|---|
| **σ = 1, baseline onset** | 10.0 | 5.5 | 11.5 |
| lowh 5 | −4.25 [−5.5, −3.0], 10/0, 0.008 | −2.5 [−2.75, −2.0], 10/0, 0.008 | −2.25 [−4.5, +0.75], 8/2, 0.13 |
| lowh 15 | −7.0 [−7.5, −6.0], 10/0, 0.008 | −3.25 [−4.5, −2.25], 10/0, 0.008 | −4.0 [−6.0, +1.0], 7/3, 0.06 |
| lastev 5 | −3.0 [−4.0, −2.25], 10/0, 0.008 | +1.5 [0, +3.0], 1/7, 0.04 | ≥ +18, 2/8, 0.03 (5/10 gate) |
| lastev 15 | −2.5 [−3.25, −0.5], 8/1, 0.13 | ≥ +19.25, 0/10, 0.008 (7/10 gate) | 0/10 gate |
| **σ = 2, baseline onset** | 9.5 | 8.75 | 23.0 (7/10 gate) |
| lowh 5 | −2.25 [−3.75, −1.5], 9/0, 0.008 | −1.25 [−3.25, 0], 7/2, 0.16 | −1.5, 6/3, 0.25 |
| lowh 15 | −4.0 [−4.5, −2.5], 10/0, 0.008 | −2.25 [−3.5, −1.0], 9/1, 0.02 | −8.5 [−18.75, −5.0], 9/1, 0.10 |
| lastev 5 | +4.25 [+2.5, +5.5], 0/10, 0.008 | 1/10 gate, 0.008 | 0/10 gate |
| lastev 15 | ≥ +14.75, 0/10, 0.008 (8/10 gate) | 1/10 gate, 0.008 | 0/10 gate |

## Conclusions

- **Integrator pre-training speeds gating at both noise levels.**
  - At σ = 1 every GRU and LSTM gates earlier (40/40).
  - At σ = 2, 35 of 40 do.
  - The vanilla RNN shows the same direction, but its Holm p is 0.06–0.25.
- **The last-evidence rule helps only where it is the natural stage-1
  solution, and only briefly.**
  - That is the case at σ = 1, for GRUs and LSTMs.
  - Held for longer, or at σ = 2 (where stage 1 is a leaky integrator), it
    delays gating or blocks it outright. At σ = 2, LSTMs gate in 2 of 20
    runs and vanilla RNNs in 0 of 20.
- **The endpoint does not change.** Every network that gates reaches its
  baseline's final retention.
