# Hazard-only GRU: what is the ~0.62 plateau? (scripts/analyze_hazard_plateau.py)

σ = 1, hazard objective, GRU, 10 seeds. Plateau checkpoint = epoch 4, final = epoch 30.
Seed 9 had not reached the plateau at epoch 4 (accuracy 0.50) and is left out of plateau ranges.

## Not a simpler evidence summary

Spearman correlation of the hazard logit with candidate summaries (median over seeds):

| feature (own best accuracy) | plateau | final |
|---|---|---|
| Bayes E[h] (0.83) | 0.27 | 0.98 |
| sign changes, all items (0.79) | 0.26 | 0.91 |
| −Σ e_k e_{k−1} (0.83) | 0.30 | 0.96 |
| sign changes, last 3 / 5 / 8 / 12 items (0.63–0.75) | 0.14–0.21 | 0.50–0.82 |
| −abs(evidence sum), leaky or not (0.63–0.66) | 0.10–0.19 | 0.39–0.49 |

A ridge fit on per-item switch features explains R² 0.11 of the plateau logit (0.90 final).
Gradient boosting on the raw signed evidence explains about 0.55 (5 seeds), but on |e|
or on products e_k e_{k−1} only ≤ 0.14. So the plateau logit depends on the *sign* of the
evidence, which a hazard estimate should not.

## Sign symmetry

The task is symmetric under e → −e. With z(e) the logit and z(−e) the logit on the
sign-flipped trials, split z into a symmetric part zs and an antisymmetric part za.

| | plateau (9 seeds) | final (10 seeds) |
|---|---|---|
| corr(z(e), z(−e)) | −0.23 to −0.07 | 0.96–0.99 |
| antisymmetric share of variance | 0.53–0.61 | 0.01 |
| ρ(za, evidence sum) | −0.81 to −0.69 (one seed +0.31) | −0.26 |
| ρ(zs, sign changes) | 0.28–0.61 | 0.91 |
| accuracy, summed evidence > 0 / < 0 | 0.62 / 0.57 (median) | 0.82 / 0.83 |

## Timing

`trajectory.csv`, `trajectory.png`: the antisymmetric share is ~1 before the plateau
(the logit tracks the signed evidence), ~0.55 on the plateau, and drops to ~0 at the
second step. The checkpoint where it falls below 0.2 equals the one where accuracy
passes 0.72 in 6/10 seeds and precedes it by 0.5–1 epoch in the other 4
(`trajectory_events.csv`).

## Reading

The plateau is not a cruder hazard heuristic (e.g. recent-switch counting). It is a
weak switch count plus a large, task-irrelevant copy of the signed belief in the
hazard readout. The second step is the separation of hazard from belief, the
same separation that joint networks show at their transition.
