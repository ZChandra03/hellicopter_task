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
- gated inversion (q4 < −0.2).

What it shows:

- At σ = 1, GRUs and LSTMs go from last evidence straight to gating, after
  hazard has become decodable.
- At σ = 2, and in vanilla RNNs, hazard-blind carry-over comes first.

**Fig 4. Geometry of the two stages.**
Script: `plot_stage_geometry.py --seed 0`; output in
`results/statespace/sigma_1/stage_geometry_seed0.png`.
Final hidden states on the top PCs, coloured by Bayes belief and by hazard:

- stage 1 is a belief line;
- stage 2 is a hazard arc with a belief fan that collapses and crosses at
  high hazard.

To do: add held-out reconstruction and top-k decoding insets, from
`stage_profiles_joint.png`.

**Fig 5. Hazard gating, behaviourally and causally.**
Script: `fig5_gating.py`.

- **A–C.** Retention by hazard quartile: stage 1 vs final, against Bayes and
  a fixed leak.
- **D.** State patching. The pre-item state is swapped with a donor trial of
  matched belief but low or high hazard. Shown for σ = 1–3 and all
  architectures, with the Bayes reference.
- **E.** Imposing a decoded hazard h* (GRU and LSTM) vs an observer that is
  told h*.

**Fig 6. Functional size of each stage.**
Script: `analyze_circuits.py`; output in
`results/circuits/sigma_1/circuit_size_joint.png`.
Latent-circuit fidelity as a function of circuit size k:

- stage 1 needs 1 unit;
- final GRUs need 3–4 units;
- LSTMs and RNNs need about 6, which comes with the caveat about the
  low-variance belief direction.

To do: add the confined-rollout functional dimension.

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

**Supplement.**

- σ = 2 and 3 versions of Figs 2, 7 and 8.
- Slow-mode stage table.
- Clamp controls: `results/causal/sigma_1/causal_joint.png`.
- Latent-circuit tables.
- Transition lead/lag tables.
