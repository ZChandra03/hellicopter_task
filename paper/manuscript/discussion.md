# Discussion (draft; citations checked 2026-12-17, see references.bib)

## Summary

Recurrent networks trained on a change-point task with an unknown hazard rate
reach a near-Bayesian solution by a consistent route.

1. They first adopt the best *hazard-blind* integrator. At low noise this is
   the last-evidence rule; at higher noise, and in vanilla RNNs, it is a fixed
   leak.
2. During this plateau a hazard signal accumulates in low-variance directions
   (incubation).
3. The signal then becomes a leading axis with its own persistent mode
   (promotion).
4. Only after that does it control how much of the old belief is kept
   (gating).

The marker that separates the stages is the sign of retention at high hazard.
A hazard-blind integrator can never produce negative retention; a Bayesian
observer inverts its belief when switches are frequent. All three
architectures reach this inversion at σ = 1 and 2. State patching shows that
the hazard information in the state causes it.

## Why a hazard-blind stage first?

The hazard-blind solutions are the easiest good solutions to find.

- **Accuracy.** The last-evidence rule is within 3 points of Bayes at σ = 1
  and equal to it at σ = 2.
- **Size.** It needs one dimension and no persistent mode, and gradient descent
  finds such a direction quickly.
- **Difficulty of the alternative.** Gating needs two things at once: a
  hazard estimate that persists across items, and a multiplicative interaction
  between that estimate and the belief update. Neither helps on its own until
  the other exists. This explains a plateau followed by an abrupt transition,
  as in staged learning in deep linear and nonlinear networks (Saxe et al.
  2014, 2019).
- **Incubation is consistent with this.** The hazard signal grows below the
  variance threshold before it is used. It may begin as a by-product of
  integrating evidence: switch counts correlate with hazard. In hazard-only
  GRUs the intermediate plateau is a hazard readout still mixed with the
  signed belief. Leaving the plateau coincides with the readout becoming
  sign-symmetric. Separating hazard from belief may therefore be the step
  that the plateau waits on.
- **The objective decides what comes first.** Without labels the order
  reverses: a network that predicts the next sample learns hazard first,
  because the direction of its prediction depends on whether hazard is above
  0.5, so no hazard-blind solution has any value. The newest sample, which
  needs a fast hazard-dependent sign, joins last. In both objectives the
  stages are ordered by what each piece of the computation is worth under
  the loss. Each transition is the point where the last missing part of the
  hazard × evidence interaction is added. The hazard-blind stage is
  therefore a consequence of reporting the current state, where ignoring
  volatility is nearly optimal. It is not a general limit on how recurrent
  networks learn this problem.

**Stepping stone or trap?** Is the hazard-blind stage a local optimum that
delays the gated solution? The pre-training experiment (Fig 11) says it
depends on which hazard-blind solution the network holds.

- **Integration helps.** Networks pre-trained as integrators in a stable
  world gate sooner after the switch. At σ = 1 all 20 GRUs and all 20 LSTMs
  are faster than their own baseline runs, and at σ = 2, 35 of 40 are
  (Holm-corrected p ≤ 0.02 in 7 of 8 comparisons).
- **The last-evidence rule helps only briefly, and only where it is the
  natural stage 1.** At σ = 1, where GRUs and LSTMs learn that rule on their
  own, 5 epochs of it are harmless or helpful. Fifteen epochs delay LSTMs by
  at least 19 epochs, and vanilla RNNs never leave.
- **Where the natural stage 1 is a leaky integrator, the heuristic traps.**
  At σ = 2, even 5 epochs of it delay every GRU. Almost no LSTM or vanilla
  RNN gates at all.

Pre-training on simpler sub-tasks is known to shape the strategies networks
later adopt (Hocker et al. 2025; Molano-Mazón et al. 2023). We add that the
content of the simple strategy matters. Integration carries a partial hazard
signal, a by-product of integrating, that the gated solution can grow from.
The last-evidence rule carries none, and it becomes harder to leave the longer
it is reinforced.

## Relation to theories of abrupt learning

Several recent accounts explain plateaus followed by abrupt transitions.
Our results fit them in specific ways.

- **Components added one at a time.** In saddle-to-saddle dynamics, networks
  add effective units or rank one step at a time (Saxe et al. 2014; Zhang,
  Saxe & Latham 2026). Gradient descent in RNNs makes low-rank changes to the
  recurrent weights (Schuessler et al. 2020). In gated networks the change
  starts as one large belief-reading component. Promotion adds further
  components, and from then on the weight updates read the hazard axis. The
  learning-dynamics transition therefore has a counterpart in the weights,
  not only in activity.
- **A search phase before restructuring.** In RNNs trained on memory tasks,
  a slow search phase with poorly aligned updates precedes an abrupt
  reorganisation of phase-space geometry (Haputhanthri et al. 2025). Our
  incubation looks like that search phase.
  - The hazard signal grows in activity.
  - Until shortly before promotion, the updates hardly read the hazard axis.
  - At promotion they turn toward it within about an epoch.
- **Learning rate and stalling.** Abrupt learning in RNNs has also been tied to
  "ghost" slow points and a critical learning rate above which learning
  stalls (Dinc et al. 2025). Our vanilla RNNs were the networks that failed to
  gate within 30 epochs at the higher learning rate. We have not tested
  whether this is that mechanism.
- **Vanilla RNNs are the exception.** Their weight change is high-rank, and
  all singular values rise together at the transition. The low-rank picture
  describes the gated networks better than the vanilla RNN.

## What the hazard objective does and does not buy

The two control objectives separate *representing* hazard from *using* it.

- **`lastev_joint` networks** learn hazard as well as joint networks and gain
  the same slow mode and dimensional expansion, but never gate. Expanded
  dimensionality and a decodable hazard are therefore not evidence of
  Bayesian computation. Their GRU reset gate even partly reads hazard, yet
  retention stays flat. Recurrent networks pre-trained on structured tasks
  show the same dissociation: a latent variable can be represented while its
  influence on the decision is gated off (Molano-Mazón et al. 2023).
- **Report-only GRUs and LSTMs** reach partial gating without being told
  about hazard. So the report objective by itself drives the network toward
  hazard-dependent updating. Hazard supervision speeds this up and completes
  it, and in vanilla RNNs it is needed for a usable hazard representation
  (hazard-only RNNs never learn it).

## Architectures

Gated architectures do not reach a qualitatively different solution: final
retention profiles and patching effects are nearly identical across GRU,
LSTM and vanilla RNN at σ = 1. Where they differ:

- **Speed and stage 1.** Gated architectures get there faster. Their stage 1
  is the last-evidence rule, whereas vanilla RNNs show weak leaky carry-over
  from the start.
- **Geometry.** In LSTMs and RNNs belief sits in a low-variance direction, so
  methods that rank dimensions by variance (participation ratio, top-k PCs,
  circuit fits in a PC basis) overstate the size of their solutions.
  Functional measures, such as confined rollouts and patching, are the better
  guide.
- **Steering.** In vanilla RNNs the hazard code cannot be steered along a
  linear axis, yet patching whole states transfers it. The code is probably
  nonlinear, for example spread along a curved manifold, and needs nonlinear
  tools to characterise.
- **Where the gate sits.** Gating needs a multiplicative interaction between
  hazard and belief, and gated architectures provide one ready-made. In the
  GRU, hazard is read by the reset gate, and clamping that gate removes most
  of the hazard dependence of retention. The update gate reads the belief, and
  the belief is carried through the candidate, so the reset gate scales and
  signs how much of the old belief enters the new state. In the LSTM the
  forget and output gates share the job. The choice of gate is not fixed by
  the architecture. Report-only GRUs, trained without a hazard target, route
  their weaker gating mainly through the update gate. This fits the finding that gating is
  what lets small recurrent networks approximate change-point inference
  (Foucault & Meyniel 2021). Our addition is which gate takes the role, and
  when: its hazard input is learned at promotion. The vanilla RNN has to build
  the interaction from the tanh nonlinearity, which may explain its slower,
  higher-rank route.

## Noise

Higher noise makes integration more valuable and hazard harder to infer.

- **σ = 2.** The hazard-blind stage becomes a distinct leaky-integration
  period lasting several epochs.
- **σ = 3.** Hazard is barely decodable and the hazard head is at chance.
  Even so, networks still show negative retention at high hazard, and
  patching in high-hazard states makes retention negative.

At high noise the networks *under*-gate relative to the Bayesian observer.
Their retention spans a narrower range: GRU q1/q4 +0.11/−0.16, against
+0.40/−0.24 for Bayes. Both ends are weaker, but the low-hazard end most:
the networks keep much less of an old belief when switches are rare.

At σ = 3 the GRU and LSTM profiles are matched best by a simple heuristic
observer. It estimates hazard as the fraction of sign changes in the evidence
so far and updates with that estimate (summed squared error over the four
quartiles: 0.007–0.009, against 0.03 for Bayes). At σ = 1 the same heuristic
fits 3–5 times worse than Bayes. So when hazard is hard to infer, the
networks settle on a cheap switch-counting proxy instead of a full hazard
posterior. Whether a switch-count variable can be found directly in the
state is a question for future work.

## Relation to work on biological change-point inference

Humans and rats adjust their evidence leak to the environment's volatility
(Glaze et al. 2015; Piet et al. 2018). Our networks show one way such
adaptive leak could be learned: a fixed leak first, then an internal estimate
of volatility that later gains control over the leak. This predicts that
learners trained on volatile environments would show fixed-leak behaviour
before hazard-dependent behaviour. A volatility signal might also be
decodable from neural activity before it affects behaviour. Both predictions
could be tested in animals trained on volatile environments while their
behaviour and neural activity are tracked across training.

## Limitations

- **Simple task.** One task with binary states and 20 items per trial. Whether
  the same stages appear with continuous states or longer horizons is open.
- **Training regime.** The main sweep uses one optimiser setting and one width.
  A smaller check (3 seeds; learning rate 10⁻³ and 10⁻⁴; 64 and 256 units)
  preserved the order of stages in every run that gated. That check is small,
  and other optimisers are untested. The pre-training experiment used two
  pre-tasks and two noise levels only.
- **Self-supervised runs.** At σ = 2 and 3 the next-sample objective carries
  almost no learning signal, so those runs speak only weakly to stage order.
  The mechanism analyses cover supervised networks only.
- **Diagnostic.** The retention measure is a linear regression on the
  Bayesian quantities. It summarises behaviour within hazard quartiles but
  does not identify the network's internal algorithm.
- **Analysis subsets.** Slow-mode and latent-circuit analyses used 5 seeds;
  latent circuits in a PC basis are biased against low-variance belief
  directions.
- **Vanilla RNNs at σ = 2.** Only 7 of 10 vanilla RNNs show the patching
  effect, and their hazard code resists linear steering.
- **Event thresholds.** Stage timings depend on thresholds. In a sweep over
  60 threshold combinations, two orderings held:
  - hazard-blind carry-over before strong gating (σ = 1 and 2);
  - hazard decodability before strong gating (σ = 1).

  "Hazard first" did not hold at σ = 2, where hazard representation and
  gating develop together. Weak gating (q4 ≈ −0.1) in vanilla RNNs appears
  early, alongside a weak hazard signal.

## Conclusion

Learning to infer in a volatile world, these networks first find a good
answer that ignores volatility. They then quietly build a representation of
volatility, and finally hand it control of their memory. In gated networks
that handover is a concrete event: new weight components that read the hazard
axis, routed through a specific gate. Which piece is learned first depends on
what the objective rewards. Without labels, volatility comes first. And the
hazard-blind stage is not simply an obstacle. Starting from an integrator
speeds gating, while a last-sample heuristic, unless held briefly where it is the
natural first stage, delays or blocks it. Looking only at
behaviour or at variance-based dimensionality would miss or misread the
middle step. Causal manipulation of the state makes it visible.
