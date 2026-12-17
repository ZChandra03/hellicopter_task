# Preprint outline and figure plan (draft)

Working title: **From hazard-blind integration to hazard-gated inference: how
recurrent networks learn change-point inference, seen in state space**

Headline chosen by the owner (2026-12-17): "hazard-blind integration →
hazard-gated inference". This replaces the earlier "last-evidence → Bayesian"
headline; last evidence is now the low-noise case of stage 1.

Status: σ = 1 analyses are complete. For σ = 2 and 3, transition timing is
done; state space, gating and stage order are running.

## Main claim

Recurrent networks (vanilla RNN, GRU, LSTM) trained on a change-point task
learn in two stages.

1. **Stage 1: the best hazard-blind integrator.** The network carries over a
   fixed fraction of its belief from item to item, whatever the hazard.
   - At low noise (σ = 1) in GRUs and LSTMs this fraction is about 0, which
     is the *last-evidence heuristic*: a one-dimensional line in state space,
     reproduced by a one-unit circuit.
   - At higher noise (σ = 2), and in vanilla RNNs, it is a *leaky
     integrator* with a fixed leak.
   - Marker: retention of the old belief is ≥ 0 in every hazard quartile.
     Nothing persists across items: every eigenvalue of the evidence-cycle
     map is ≤ 0.8.
2. **Stage 2: hazard-gated inference**, reached in three phases:
   - **incubation:** a hazard signal grows in low-variance directions during
     the plateau (learned; untrained networks show R² ≈ 0);
   - **promotion:** hazard abruptly becomes a leading state-space axis. This
     is the dimension expansion. Hazard behaviour appears at the same time,
     as does a single marginally stable slow mode aligned with hazard;
   - **gating:** the hazard axis comes to control whether the old belief is
     kept (low hazard) or **inverted** (high hazard). In state space the
     belief fans out from the hazard arc and the fan flips above h = 0.5.
   - Marker: **negative retention in the top hazard quartile.** The Bayesian
     observer is at −0.34; the networks reach −0.31 to −0.34 at σ = 1. A
     hazard-blind integrator can never produce a negative value.

**Methods point.** The "prior weight" b/a (regressing the report on the Bayes
prior) cannot tell the two stages apart. A leaky integrator with leak 0.6
already scores 0.73. The paper therefore uses top-quartile retention as the
marker of hazard-gated inference.

**Necessity.** Gating needs both a hazard representation and a report objective
that rewards using it.

- `lastev_joint` networks learn hazard, its slow mode and the dimension
  expansion, but never gate.
- The report-only vanilla RNN learns neither hazard nor gating.

## Sections and figures

1. **Task and reference strategies.**
   - Fig 1:
     - task schematic and input encoding;
     - the Bayesian observer, the last-evidence heuristic and the best
       fixed-leak integrator, for each σ;
     - accuracy of each, and agreement on conflict trials;
     - retention by hazard quartile for each strategy: the diagnostic.
2. **Learning goes through a hazard-blind stage, then a hazard-gated one.**
   - Fig 2: learning curves for 3 architectures × 4 objectives at σ = 1, with
     seed traces:
     - hazard accuracy;
     - q1 and q4 retention;
     - conflict accuracy;
     - prior weight, with its caveat.
   - Fig 3: stage order per run (`results/stage_order`). For each σ and
     architecture:
     - t_integrate (q1 > 0.1);
     - t_hazard (hazard R² > 0.5);
     - t_invert (q4 < −0.2).

     At σ = 1, t_invert follows hazard in every seed: 10/10 GRU and RNN,
     9/10 LSTM. At σ = 2, integration precedes inversion by 2–17 epochs.
3. **Geometry of the two stages.**
   - Fig 4: `stage_geometry`, line versus hazard arc plus belief fan.
     Held-out reconstruction, and decoding from the top-k PCs.
   - Fig 5: gating by hazard quartile (network vs Bayes vs leaky integrators),
     stage 1 vs stage 2.
   - Fig 6: functional dimension. Latent circuits and confined rollouts:
     1 unit in stage 1; 3–4 units in stage 2 for the GRU; LSTM/RNN caveat.
4. **How the gated structure forms.**
   - Fig 7: incubation → promotion → gating over epochs, aligned to the
     transition:
     - hazard decoding from the full state vs the top-2 PCs;
     - variance outside the stage-1 plane;
     - subspace angle and CKA to the final network;
     - q4 retention.
   - Fig 8: slow modes. One evidence-cycle eigenvalue reaches |λ| ≈ 1,
     aligned with hazard, at promotion.
5. **Causal tests (planned).**
   - Clamp or ablate the hazard axis in trained stage-2 networks. Prediction:
     q4 retention returns to ≥ 0 (hazard-blind) and conflict accuracy drops.
     Belief and the last-evidence report stay intact.
   - Shift the state along the hazard axis. Prediction: the report's
     retention moves as the Bayes observer's would for a different hazard.
   - Optional: freeze the incubating hazard direction during the plateau and
     test whether promotion is delayed.
6. **Controls.** `report`-only, `lastev_joint` and `hazard`-only training:
   - a hazard representation without gating (`lastev_joint`);
   - gating without hazard supervision (GRU and LSTM report-only);
   - scaffolding in the vanilla RNN, which fails at hazard alone but succeeds
     jointly.
7. **Robustness across noise.**
   - σ = 2: same two stages, with a longer leaky stage 1.
   - σ = 3: hazard behaviour cannot be learned (the hazard head stays at
     chance; even Bayes reaches only 0.55). The report still integrates
     (prior weight about 0.5); whether it gates is pending.
   - Architecture differences: the LSTM gates earliest; in the vanilla RNN,
     stage 1 is leaky; in the LSTM and RNN, belief is a low-variance
     direction.
8. **Discussion.**
   - Fixed vs adaptive leak, as in human and rodent change-point work (Glaze
     et al.).
   - Staged learning, plateaus and saddles.
   - Representations form before they are used: hazard is represented
     before it gates the belief.
   - Variance-based dimensionality can mislead.
   - Limitations: one task family, small networks, a fixed optimiser.

## Open items

- [ ] σ = 2/3 state space: stage comparison, gating, stage order (running)
- [ ] Causal tests: hazard-axis ablation and shift (section 5)
- [ ] Final figure set (Figs 1–8) as scripts in `paper/scripts/fig_*.py`
- [ ] Better latent circuits for LSTM/RNN: a task-relevant basis seeded from
  the PC fit
- [ ] Hazard-only GRU two-step plateau (parked; not recent-switch counting)
- [ ] Optional: learning-rate / width check of the stage order
- [ ] Optional: a reduced two-variable model of the plateau and promotion
