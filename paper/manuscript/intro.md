# Introduction (draft; citations checked 2026-12-17, see references.bib)

<!-- Framing: hazard-blind integration -> hazard-gated inference (owner decision 2026-12-17). -->

Inference in a changing environment means two things at once. An observer
must track a latent state. It must also learn how volatile that state is,
which sets how far the next observation should override the current belief.
The normative answer for change-point tasks is well known:

- a Bayesian observer weighs each new sample against a prior whose strength
  depends on the hazard rate, and can infer that rate online (Adams & MacKay
  2007; Wilson, Nassar & Gold 2010; Glaze, Kable & Gold 2015);
- humans and rats adapt how quickly they discount old evidence to the
  volatility of the environment: humans approximately (Glaze et al. 2015),
  rats close to the optimal timescale (Piet, El Hady & Brody 2018).

How a generic learning system *arrives* at such a computation is less clear.

Neural networks trained on inference tasks often end up close to the
Bayesian answer:

- generic networks trained with error-based feedback approach near-optimal
  probabilistic inference across psychophysical tasks (Orhan & Ma 2017);
- RNNs trained on a hierarchical inference task behave close to a Bayesian
  observer and use a low-dimensional belief subspace (Schaeffer et al. 2020).

Their solutions can be reverse-engineered as low-dimensional dynamical
systems:

- line and point attractors and slow manifolds (Sussillo & Barak 2013;
  Mante et al. 2013);
- low-rank connectivity (Mastrogiuseppe & Ostojic 2018; Dubreuil et al.
  2022);
- latent-circuit models (Langdon & Engel 2025).

The closest prior work trained small gated RNNs to predict sequences
generated with change points (Foucault & Meyniel 2021). Those networks
approached the optimal predictor and adapted their effective learning rate to
volatility without any change in weights. That study, like most
reverse-engineering work, analysed networks at the end of training.

Separately, work on learning dynamics shows that networks often learn in
stages, with long plateaus separated by abrupt transitions:

- in deep linear and nonlinear networks, through saddle-to-saddle dynamics
  that add one effective unit or rank at a time (Saxe et al. 2014, 2019;
  Zhang, Saxe & Latham 2026);
- in RNNs, where abrupt transitions follow a slow search phase and coincide
  with a sudden reorganisation of phase-space geometry (Haputhanthri et al.
  2025; Dinc et al. 2025; Ger & Barak 2025).

It has been argued that reverse engineering networks *during* training could
link their solutions to learning (Barak 2017). Few studies have done this for
an inference task with a normative solution: how does the low-dimensional
structure behind a near-optimal solution form during training, and what does
the network compute along the way?

We study this question in a change-point task with an unknown,
trial-specific hazard rate.

- **Task.** Networks see 20 noisy samples of a binary latent state that
  switches with hazard h. They report the final state and whether h is high.
- **The two strategies differ only on some trials.** A simple
  "last-evidence" heuristic, which reports the sign of the final sample, is
  nearly as accurate as the Bayesian observer overall: 0.84 vs 0.87 at
  σ = 1. The two disagree on a well-defined subset of *conflict* trials,
  where the Bayesian answer goes against the last sample.
- **Accuracy alone therefore cannot show which computation a network uses.**
  We need a marker that separates the strategies on the trials where they
  differ.

We train vanilla RNNs, GRUs and LSTMs (10 seeds each) at three noise levels
and under four objectives, and save checkpoints densely. A key methods point
first. A network's report can be regressed on the Bayesian prior, but the
weight it gets cannot separate hazard-based inference from plain leaky
integration. We therefore measure how much of the previous belief the network
keeps, within each quartile of the Bayesian hazard estimate. A hazard-blind
integrator keeps a non-negative fraction at every hazard level. Only
hazard-gated inference *inverts* the old belief when hazard is high. With this
marker we find:

1. **Stage 1: hazard-blind integration.** All three architectures first
   settle on the best hazard-blind integrator available to them.
   - At low noise in GRUs and LSTMs this is the last-evidence heuristic: a
     one-dimensional line in state space, reproduced by a one-unit circuit.
   - At higher noise, and in vanilla RNNs, it is a leaky integrator with a
     fixed leak.
   - Either way, nothing persists from one item to the next beyond that
     fixed leak.
2. **Incubation.** During this plateau a hazard signal grows in low-variance
   directions of the state space.
3. **Promotion.** At the behavioural transition the hazard signal abruptly
   becomes a leading axis, and the network gains a single slow mode aligned
   with it: a memory of the trial's volatility. This is the "dimensionality
   expansion" seen in participation ratio and held-out reconstruction.
4. **Gating.** Only afterwards, over several epochs, does the hazard axis
   come to control the belief update: the old belief is kept at low hazard
   and inverted at high hazard. In state space the belief fans out from the
   hazard axis, and the fan flips above h = 0.5. Quartile by quartile, the
   network's retention matches the Bayesian observer's.
5. **What gating needs.** It requires both a hazard representation and a
   report target that rewards using it. Networks trained to report the last
   sample learn hazard, its slow mode and the dimension expansion, but they
   never gate.
6. **Causality.** The hazard signal in the state is the gate. We swap a
   network's state for one with the same belief but a different hazard; the
   swap sets the sign of retention in all 30 final networks at σ = 1,
   including vanilla RNNs. In GRUs and LSTMs, imposing a decoded hazard value
   along its encoding axis reproduces the retention of an ideal observer told
   that value.
7. **Mechanism.** In gated networks, promotion is also an event in the
   weights. New components of the recurrent weight change appear, and from
   then on the updates read the hazard axis. In the GRU the reset gate
   implements the gating: clamping it removes most of the hazard dependence.
   In the LSTM the forget and output gates share the job.
8. **Without labels, the order reverses.** Networks trained only to predict
   the next sample never pass through a hazard-blind stage. Under that
   objective ignoring hazard is worthless, so they learn hazard first and
   integrate the newest sample last, again after a plateau and an abrupt
   transition.
9. **Stepping stone or trap.** Pre-training networks as hazard-blind
   integrators speeds up later gating at both noise levels tested.
   Pre-training them to copy the last sample delays or blocks gating, unless
   it is brief and the network would have learned that rule anyway.
10. **Robustness.**
   - **Noise.** The same two stages appear at higher noise, where stage 1 is
     a longer leaky integration. There, the hazard representation and gating
     grow together rather than one after the other.
   - **Training settings.** The order of stages is unchanged by learning
     rate or network width, and the conclusions survive a sweep over the
     event thresholds.
   - **Architectures.** In the LSTM and RNN the belief ends up in a
     low-variance direction, so variance-based dimensionality overstates how
     complex the solution is.

Together, these results describe how a recurrent network replaces a fixed
leak with an adaptive, hazard-dependent one, the normative solution
(Glaze et al. 2015). The intermediate stage, in which hazard is
represented but not yet used, cannot be seen in behaviour but is clear in
state space.
