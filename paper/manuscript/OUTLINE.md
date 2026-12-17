# Preprint outline and figure plan (draft)

Working title: **From a line to a gated fan: how recurrent networks move from a
last-evidence heuristic to Bayesian change-point inference**

Status: an outline only, based on sigma = 1 results
(`results/transitions/sigma_1`, `results/statespace/sigma_1`). Every number
still has to be checked on sigma 2 and 3 and finalised.

## Main claim (proposed)

Recurrent networks (vanilla RNN, GRU, LSTM) trained on a change-point task go
through two stages:

1. They first learn a **one-dimensional last-evidence line**.
2. They then reach a near-Bayesian solution, in three phases:
   - **incubation:** a hazard signal grows in low-variance directions during a
     long behavioural plateau;
   - **promotion:** hazard abruptly becomes a leading state-space axis, which
     is the dimension expansion; it coincides with hazard behaviour;
   - **gating:** the hazard axis comes to control how much of the previous
     belief survives each update. In state space this looks like a fan that
     opens at low hazard and inverts above h = 0.5.

The Bayesian report appears only in the gating phase. It requires both a
hazard representation and a report objective that rewards integration; the
`lastev_joint` and `report`-only controls show this.

## Sections and figures

1. **Task and the two reference strategies.**
   - Fig 1: task schematic, input encoding and the targets.
   - Accuracy of last evidence vs the Bayesian observer for each sigma.
   - Conflict trials, where last evidence is misleading, as the diagnostic.
   - The prior-weight decomposition: Bayes log-odds = llr + prior.
2. **Learning goes through a heuristic plateau, then a Bayesian transition.**
   - Fig 2: learning curves for the 3 architectures × 4 objectives. Hazard
     accuracy, prior weight b/a and conflict accuracy, with seed traces.
   - Fig 3: curves aligned to each run's hazard transition. The hazard
     behaviour, the PR expansion and the report's prior weight occur in that
     order. Lead/lag statistics (`lead_lag.csv`).
3. **Geometry of the two stages.**
   - Fig 4: `stage_geometry` (line vs hazard arc plus a belief fan).
     Held-out reconstruction, and decoding from the top-k PCs.
   - Fig 5: hazard gating. Retention by hazard quartile, network vs Bayes,
     for the heuristic and Bayesian stages. Gating index over training.
   - Fig 6: functional dimension. Latent-circuit fits and confined rollouts,
     heuristic (1 unit) vs Bayesian (3–4 units, GRU).
4. **How the new structure forms.**
   - Fig 7: incubation → promotion → gating, over epochs aligned to the
     transition. Hazard decodability from the full state vs the top-2 PCs,
     variance outside the heuristic plane, subspace angle and CKA to the
     final state, and the gating index.
   - Slow modes: a near-unit eigenvalue of the evidence-cycle map, aligned
     with hazard, emerges at the transition (`dynamics.csv`, in progress).
5. **What drives the transition (controls).**
   - Fig 8: `report`-only, `lastev_joint` and `hazard`-only. Hazard
     representation and dimension expansion without gating (`lastev_joint`).
     A Bayesian report without hazard supervision (GRU and LSTM report-only).
     The vanilla RNN fails at hazard alone but succeeds jointly, which
     suggests scaffolding.
6. **Robustness.**
   - Noise levels sigma 1–3 (sweep running).
   - Architecture differences: the LSTM transitions earliest; the vanilla RNN
     starts as a leaky integrator; in the LSTM and RNN the belief becomes a
     low-variance direction.
7. **Discussion.**
   - Relation to work on staged learning, plateaus and saddles, and
     low-rank / latent-circuit analysis of RNNs.
   - Variance-based dimensionality can mislead (the belief is low-variance).
   - Limitations: one task family, small networks, a fixed optimizer.

## Open items

- [ ] sigma 2 and 3: transitions, stages, gating
- [ ] Slow modes / fixed points per stage (running for sigma 1)
- [ ] LSTM/RNN latent-circuit fits (running)
- [ ] The two-step hazard curve of the hazard-only GRU: the plateau at 0.62 is
  not explained by sign-change counting (R² 0.13) or by |mean evidence|
  (corr. about 0.3)
- [ ] Gating-index baseline for hazard-blind integrators: simulate a leaky
  integrator with the decay fitted to the vanilla RNN
- [ ] Optional: a learning-rate / width check that the stage ordering is not
  specific to lr 3e-4 and 128 units
- [ ] Optional: a simplified theory model (a two-variable reduced circuit
  showing the plateau / promotion)
