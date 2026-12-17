# Plan: mechanism analyses (directions 1, 4, 5): not yet run

Script to write: `scripts/analyze_mechanism.py`. Scope: σ = 1, joint objective, 3 architectures × 10 seeds.
Checkpoints: every 0.5 epoch up to epoch 15, then every epoch up to 30 (about 46 per run).
Compare every event time with t_hazard and t_gate in `results/stage_order/stage_order.csv`.

**1. Rank of the recurrent weight change.**
- Take the SVD of ΔW(t) = W_hh(t) − W_hh(0), per gate block (GRU r/z/n; LSTM i/f/g/o) and for the whole matrix.
- Report s1..s5, stable rank, and the cos² of the hazard and belief *encoding* directions (h-part of Cov(X, y)/Var y) with the top-3 right singular vectors.
- Repeat for the increment between consecutive checkpoints. This is the gradient-alignment test (Haputhanthri). It also asks whether the weight change points along the hazard axis *before* hazard becomes decodable.

**4. Gate paths.**
- Local retention r = [w_rep · J_cycle e_b] / [dz/dllr]. Use JVPs over the real inputs from item k−1 to item k, at k = 6..19. Here e_b = Cov(X, L)/Var(L), and dllr = 2·de/σ².
- r is in b/a units; compare its hazard-quartile means with Bayes at σ = 1 (q1 +0.38, q4 −0.34).
- Decompose r with three variants of the step function, using detach:
  - full;
  - gates detached (gate values fixed);
  - gates and candidate detached (direct z⊙h path / f⊙c path).

**5. Jacobian spectrum.**
- Eigenvalues of J_cycle at 50 states: top 8 |λ| plus the 50/90% quantiles of the bulk.
- Count the outliers beyond the bulk and find when each one leaves it.
