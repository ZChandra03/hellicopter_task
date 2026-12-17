# Abstract (draft)

Inference in a changing world requires tracking both a latent state and how
often it changes. We ask how recurrent networks learn to do this.

**Setup.** We trained vanilla RNNs, GRUs and LSTMs (10 seeds each, three noise
levels) on a change-point task with a trial-specific, unknown hazard rate.
We tracked their behaviour, state-space geometry and dynamics across dense
training checkpoints.

**Marker.** Overall accuracy cannot separate simple heuristics from Bayesian
inference, so we introduce a marker that can: how much of the previous belief
the network retains, as a function of the inferred hazard. Any hazard-blind
integrator keeps a non-negative share. Only hazard-gated inference inverts the
old belief when switches are frequent.

**Two-stage learning.**
- **Stage 1.** All architectures first learn the best hazard-blind
  integrator: the last-evidence rule at low noise, and a fixed leak at higher
  noise and in vanilla RNNs. This solution is one-dimensional and has no
  persistent dynamics.
- **Incubation.** During this plateau a hazard signal grows in low-variance
  directions.
- **Promotion.** At the transition the signal becomes a leading axis with its
  own slow mode.
- **Gating.** Over the following epochs this axis gains control of the belief
  update, and retention converges on the Bayesian profile.

**Causal tests.** Swapping a network's state for one with the same belief but
a different hazard sets the sign of retention in every final network at low
noise. Imposing a decoded hazard value reproduces the retention of an ideal
observer told that value.

**Controls.** Networks trained to report the last sample while predicting
hazard represent hazard and expand their dimensionality, but never gate.
Representing volatility is therefore not the same as using it.

**Conclusion.** These results describe how a network replaces a fixed leak
with an adaptive, hazard-dependent one. They also show that variance-based
dimensionality can mislead about the computation.
