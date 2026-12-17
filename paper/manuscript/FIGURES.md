# Figure plan (draft captions)

Every figure is rebuilt by a script in `paper/scripts/`. The PNG and PDF go to
`paper/results/figures/` unless stated otherwise.

**Fig 1. Task, reference strategies and the gating diagnostic.**
Script: `fig1_task.py`.

- **A.** One example trial: evidence, latent state, Bayes belief and Bayes
  hazard estimate.
- **B.** Report accuracy at σ = 1, 2, 3 for the Bayesian observer, the
  last-evidence rule and the best fixed-leak integrator. Validation set; the
  fixed leak is fitted on that same set.
- **C.** Retention of the previous belief, b/a in z ≈ a·λ_K + b·L_{K−1},
  by quartile of the Bayes hazard estimate. The Bayesian observer inverts
  the old belief at high hazard. Hazard-blind integrators never give a
  negative value, whatever their leak.

**Fig 2. Learning goes through a hazard-blind stage, then a hazard-gated one.**
Script: `fig2_learning.py --sigma 1` (and `--sigma 2` for the supplement).
Panels show 10 seeds per architecture with their median.

- Hazard-head accuracy and hazard R² from the full state.
- Retention in the lowest (q1) and highest (q4) hazard quartile, with Bayes
  references.
- Accuracy on trials where the last evidence is misleading, and the prior
  weight b/a.

**Fig 3. Stage order per run.**
Script: `fig3_stage_order.py`, after `analyze_stage_order.py`.
For each σ × architecture, every seed is one row with three marked events:

- carry-over begins (q1 > 0.1);
- hazard becomes decodable (R² > 0.5);
- gating: q4 < −0.2 while q1 > 0.05.

Open markers at the right edge: event never reached within 30 epochs.

What it shows:

- At σ = 1, GRUs and LSTMs go from last evidence straight to gating, after
  hazard has become decodable.
- At σ = 2, and in vanilla RNNs, hazard-blind carry-over comes first.

**Fig 4. Geometry of the two stages.**
Script: `fig4_geometry.py --sigma 1 --seed 0 --arch gru`.

- **A–C.** Final hidden states of one GRU (seed 0; stage 1 at epoch 5.5,
  final at epoch 30) on the top PCs, coloured by Bayesian log-odds (A, B) and
  posterior hazard E[h] (C). Stage 1 is a belief
  line (69% of variance on PC1). The final network adds a hazard axis (PC2),
  and belief fans out from it.
- **D.** The same final states split into low- and high-hazard quartiles: the
  belief fan reverses orientation at high hazard.
- **E–H.** Medians over 10 seeds per architecture:
  - held-out reconstruction from the top-k PCs;
  - belief R² and hazard R² from the top-k PCs;
  - participation ratio.

  In final LSTMs and RNNs, belief needs 4–6 PCs: it lives in a low-variance
  direction.

**Fig 5. Hazard gating, behaviourally and causally.**
Script: `fig5_gating.py`.

- **A–C.** Retention by hazard quartile: stage 1 vs final, against Bayes and
  a fixed leak.
- **D.** State patching. The pre-item state is swapped with a donor trial of
  matched belief but low or high hazard. Shown for σ = 1–3 and all
  architectures. The Bayes reference is the ideal observer patched the same
  way: its joint state-hazard posterior is taken from the donor.
- **E.** Imposing a decoded hazard h* (GRU and LSTM) vs an observer that is
  told h*.

**Fig 6. Functional size and dynamics.**
Script: `fig6_size.py`.

- **A–B.** Agreement of the report and hazard heads with the full network when
  the state is confined to its top-k PCs at every step. Stage 1 needs 1 PC
  (GRU) or 2 PCs (LSTM). Final networks need 4 (GRU), about 6 (LSTM) and 8
  (RNN).
- **C.** Latent-circuit fits with 5 seeds: stage 1 needs 1 unit; final GRUs
  need 3–4 units.
- **D.** Slowest |λ| of the zero-evidence cycle map. It is 0.5–0.9 in stage 1,
  and about 1 in final joint and `lastev_joint` networks (the hazard memory).
  Report-only GRUs reach 0.95; report-only LSTMs and RNNs reach 0.6–0.85.

**Fig 7. Formation of the gated solution.**
Script: `fig7_formation.py --sigma 1`.
Curves aligned to the hazard-accuracy t50; median and IQR over seeds:

- **A.** Hazard R² from the full state (incubation).
- **B.** Hazard R² from the top-2 PCs (promotion).
- **C.** Variance outside the stage-1 plane.
- **D.** Angle to the final subspace.
- **E.** Slowest eigenvalue of the evidence-cycle map (the hazard memory).
- **F.** High-hazard retention (gating).

**Fig 8. What gating needs.**
Script: `fig8_controls.py --sigma 1`.
Final networks for each training objective:

- hazard R² from the full state and from the top-2 PCs;
- participation ratio;
- high-hazard retention.

The `lastev_joint` networks represent hazard and expand their state space but
never gate. Report-only GRUs and LSTMs gate without hazard supervision.

**Fig 9. What changes in the weights and gates.**
Script: `analyze_mechanism.py --sigma 1`, after `extract_mechanism.py`.
Joint networks at σ = 1, 10 seeds per architecture, aligned to each run's
hazard decodability time (dotted line; dashed line: median gating time).
Lines are medians and bands the interquartile range, shown where at least 5
seeds contribute.

- **a.** The three largest singular values of the recurrent weight change
  ΔW = W(t) − W(0).
- **b.** How much of the final hazard encoding direction lies in the top three
  input directions of the weight increment over the preceding half epoch, and
  of the total ΔW.
- **c.** Local retention of the belief through one item cycle, in the lowest
  and highest hazard quartile. For gated networks, also high-hazard
  retention with the gates' state dependence removed.
- **d.** The three largest eigenvalue moduli of the item-cycle Jacobian, and
  the 90th percentile of the bulk.

**Fig 10. Without labels, hazard comes first.**
Script: `analyze_nextev.py --objective nextpred --sigma 1`.
Networks trained only to predict the next sample, with the prediction read
just before that sample arrives. Thin lines are individual seeds.

- **Top.** Correlation of the prediction with the Bayesian predictive
  log-odds, and with the newest sample's llr. The latter is useless on its
  own, because hazard is uniform on (0, 1).
- **Middle.** Hazard R² decoded from the full state.
- **Bottom.** Regression weights on the newest sample, (1 − 2h)·llr, and on
  the older evidence after the hazard transform, (1 − 2h)·prior, each
  relative to the Bayesian observer's weight (dashed line, 1).

**Supplement.**

- σ = 2 and 3 versions of Figs 2, 7, 8 and 10; σ = 2 version of Fig 11.
- Slow-mode stage table.
- Clamp controls: `results/causal/sigma_1/causal_joint.png`.
- Latent-circuit tables.
- Transition lead/lag tables.

## Figure 11. Hazard-blind pre-training

`results/figures/fig11_pretrain_sigma_1.pdf` (`scripts/analyze_pretrain.py`);
the σ = 2 version is in the Supplement.

**Hazard-blind pre-training: integration speeds up gating; a heuristic can
block it.** Joint training at σ = 1 after 0, 5 or 15 epochs of report-only
pre-training on a hazard-blind task:
- "Last evidence": report the sign of the last sample.
- "Stable world": report the true state on trials with hazard < 0.2.

Columns are GRU, LSTM and vanilla RNN.

- **Rows 1–3.** Full-state hazard R², and retention in the low-hazard (q1)
  and high-hazard (q4) quartiles. The x-axis is epochs after the switch to the
  joint objective. Lines are medians over 10 seeds that share initial weights
  and data order across conditions. Dashed lines mark the Bayesian observer's
  retention.
- **Row 4.** Change in gating onset relative to the same seed's baseline run,
  one dot per seed. Open dots are runs that never gated within 30 epochs,
  placed at the censoring value, so they are lower bounds. Bars are medians.
  Stars give Holm-corrected Wilcoxon p (** < 0.01, * < 0.05).
