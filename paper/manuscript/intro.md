# Introduction (draft; citations marked [verify] still to be checked)

Inference in a changing environment means two things at once. An observer
must track a latent state. It must also learn how volatile that state is,
which sets how far the next observation should override the current belief.
The normative answer for change-point tasks is well known:

- a Bayesian observer weighs each new sample against a prior whose strength
  depends on the inferred hazard rate (Adams & MacKay 2007; Wilson, Nassar &
  Gold 2010; Glaze, Kable & Gold 2015 [verify]);
- people and rats approximate this adaptive leak (Glaze et al. 2015; Piet,
  El Hady & Brody 2018 [verify]).

How a generic learning system *arrives* at such a computation is less clear.

Recurrent neural networks (RNNs) trained on inference tasks often end up
close to the Bayesian answer:

- Orhan & Ma (2017) [verify];
- Schaeffer et al. (2020) [verify].

Their solutions can be reverse-engineered as low-dimensional dynamical
systems:

- line and point attractors and slow manifolds (Sussillo & Barak 2013;
  Mante et al. 2013) [verify];
- low-rank connectivity (Mastrogiuseppe & Ostojic 2018; Dubreuil et al.
  2022) [verify];
- latent-circuit models (Langdon & Engel 2025) [verify].

Separately, work on learning dynamics shows that networks often learn in
stages, with long plateaus separated by abrupt transitions (Saxe et al.
2014, 2019; [verify]). Few studies connect the two: how does the
low-dimensional structure behind a near-optimal solution form during
training, and what does the network compute along the way?

We study this question in a change-point task with an unknown,
trial-specific hazard rate.

- **Task.** Networks see 20 noisy samples of a binary latent state that
  switches with hazard h. They report the final state and whether h is high.
- **The two strategies differ only on some trials.** A simple
  "last-evidence" heuristic, which reports the sign of the final sample, is
  nearly as accurate as the Bayesian observer overall: 0.84 vs 0.87 at
  σ = 1. The two disagree on a well-defined subset of *conflict* trials,
  where the Bayesian answer goes against the last sample.
- **This gives a behavioural marker of the transition.** The weight a
  network puts on its carried-over belief, relative to the last sample, is 0
  for the heuristic and 1 for the Bayesian observer.

We train vanilla RNNs, GRUs and LSTMs (10 seeds each) under four objectives
and save checkpoints densely. We find:

1. **Two stages.** All three architectures first settle on the last-evidence
   heuristic. In state space it is a one-dimensional line: a one-unit circuit
   reproduces the report.
2. **Incubation before the transition.** During the heuristic plateau, a
   hazard signal grows in low-variance directions of the state space.
3. **Promotion.** At the behavioural transition the hazard signal abruptly
   becomes a leading axis. This is the "dimensionality expansion" seen in
   participation ratio and held-out reconstruction.
4. **Gating.** Only afterwards, over several epochs, does the hazard axis
   come to control how much of the previous belief survives each update. In
   state space the belief fans out from the hazard axis, and the fan inverts
   above h = 0.5. The network's hazard-dependent retention matches the
   Bayesian observer's quartile by quartile.
5. **What the report needs.** The report becomes Bayesian only during
   gating. Gating requires both a hazard representation and a report target
   that rewards integration: networks trained to report the last sample
   learn hazard and expand their state space but never gate.
6. **Architecture differences in detail.** The vanilla RNN starts as a
   leaky integrator. In the LSTM and RNN the belief ends up in a
   low-variance direction, so variance-based dimensionality overstates the
   solution's complexity.

Together, these results describe how a recurrent network builds a
near-Bayesian computation on top of a heuristic one. The intermediate stage
(hazard represented but not yet used) is invisible in behaviour, but clear in
state space.
