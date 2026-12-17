# Results (draft)

Numbers are medians over 10 seeds at σ = 1 for the joint objective unless
stated otherwise. Paired Wilcoxon tests; p = 0.002 means all 10 seeds agree.
Sources: `results/*/sigma_k/RESULTS.md`.

## 1. A behavioural marker that separates hazard-blind from hazard-gated updating

The last-evidence rule is almost as accurate as the Bayesian observer:
0.831 vs 0.863 report accuracy at σ = 1, 0.693 vs 0.693 at σ = 2 and
0.613 vs 0.624 at σ = 3 (Fig 1B). The best fixed-leak integrator is only
slightly better than last evidence (leak 0.10–0.20).

Accuracy therefore says little about which computation a network uses. We
instead regress the network's final report logit on two terms: the
log-likelihood ratio of the last sample, and the Bayesian belief before it,
L_{K−1}. We do this separately in each quartile of the Bayesian hazard
estimate (Fig 1C). The ratio of the two weights, b/a, is the *retention* of
the previous belief.

- **Bayesian observer.** Retention falls from +0.38 at low hazard to −0.34
  at high hazard. When switches are frequent, the old belief predicts that
  the state has flipped.
- **Hazard-blind integrators.** A fixed leak keeps a non-negative share of
  the old belief in every quartile. Leak 0.4 gives +0.24 in the highest
  quartile, and leak 0.6 gives +0.32.
- **Last-evidence rule.** Retention is 0 everywhere.

Negative retention in the top hazard quartile is therefore a signature of
hazard-gated inference that no hazard-blind strategy can produce. A simpler
"prior weight", which regresses the report on the Bayesian prior over all
trials, cannot make this distinction: a leaky integrator with leak 0.6
already scores 0.73.

## 2. Networks first learn a hazard-blind integrator, then hazard-gated inference

Learning curves for all three architectures show a long plateau, followed by
a transition in hazard behaviour (Fig 2).

**During the plateau,** retention does not depend on hazard.

- GRU and LSTM at σ = 1: retention ≈ 0 in every quartile. These networks
  report the last sample.
- Vanilla RNN at σ = 1: q1 retention +0.04 at stage 1, a weak leaky carry-over.

**After the transition,** retention becomes hazard-dependent and approaches the
Bayesian profile in every architecture:

| final retention | q1 | q4 |
|---|---|---|
| GRU | +0.29 | −0.34 |
| LSTM | +0.29 | −0.34 |
| RNN | +0.27 | −0.31 |
| Bayesian observer | +0.38 | −0.34 |

**Event times per run (Fig 3).**

- At σ = 1, gating (q4 < −0.2 while q1 > 0.05) follows hazard decodability
  (R² > 0.5), or coincides with it, in all 30 seeds.
- At σ = 2, where integrating over samples pays more, hazard-blind carry-over
  (q1 > 0.1) begins 2–17 epochs *before* inversion. This holds in
  10/10 GRU seeds, 8/10 LSTM seeds and all 8 RNN seeds that reach inversion.
  GRU median: carry-over at epoch 4.75, inversion at 9.5. At this noise level
  GRUs and LSTMs often begin to gate while hazard R² is still below 0.5.
- **Threshold sensitivity.** We varied all three thresholds over 60
  combinations (`results/stage_order/RESULTS.md`).
  - Two orderings hold across that range: strong gating (q4 ≤ −0.2) comes
    after hazard-blind carry-over at σ = 1 and 2, and after hazard becomes
    decodable at σ = 1.
  - At σ = 2, whether hazard R² passes a threshold before gating depends on
    the thresholds. Here hazard representation and gating develop together.
  - Vanilla RNNs at σ = 1 show weak gating (q4 ≈ −0.1) early, together with
    a still-weak hazard signal.

The first stage is therefore the best hazard-blind integrator available. It
is the last-evidence rule at low noise, and a fixed leak at higher noise and
in vanilla RNNs.

## 3. Geometry: a line, then a hazard arc that gates a belief fan

**Stage 1 is close to one-dimensional** (Fig 4).

- Two PCs explain 0.99 (GRU), 0.94 (LSTM) and 0.97 (RNN) of held-out state
  variance.
- Belief is decodable from the leading PCs; hazard is absent from them
  (top-2 R² ≈ 0).
- Confining the GRU to its first PC preserves its report in 10/10 seeds.
- A one-unit latent circuit reproduces 99.5% of GRU report decisions.
- No direction persists across items: the largest eigenvalue of the
  evidence-cycle Jacobian is 0.6–0.8.

**Stage 2 adds a hazard axis.**

| final networks | GRU | LSTM | RNN |
|---|---|---|---|
| hazard R², top-2 PCs | 0.94 | 0.89 | 0.81 |
| participation ratio, stage 1 → final | 2.0 → 4.1 | 1.6 → 3.4 | 5.2 → 7.4 |

- Final states lie on a curved hazard arc. Belief fans out from it: its two
  branches separate widely at low hazard and collapse and cross at high
  hazard.
- Each network gains exactly one eigenvalue of modulus ≈ 1. Its eigenvector
  aligns with the hazard decoder rather than the belief decoder (GRU |cos|
  0.47 vs 0.16), i.e. it is a memory of the trial's volatility.
- The GRU report needs 3–4 latent units. In LSTMs and RNNs, belief moves to
  a low-variance direction, so circuits built from the top PCs need about 6
  units. Variance-ranked dimension therefore overstates the size of these
  solutions.

## 4. How the gated solution forms: incubation, promotion, gating

Aligning every run to its hazard transition reveals three phases (Fig 7).

1. **Incubation.** During the plateau, hazard becomes increasingly decodable
   from the full state while staying out of the leading PCs. In the GRU, R²
   rises from 0.18 to 0.29 to 0.43 at 4, 2 and 1 epochs before the
   transition. Untrained networks give ≈ 0.
2. **Promotion.** Within about one epoch, hazard enters the top-2 PCs (GRU:
   0.00 → 0.44 → 0.71). At the same time, about half of the variance leaves
   the stage-1 plane, the participation ratio jumps, the hazard head starts
   to work, and the hazard slow mode reaches |λ| ≈ 1.
3. **Gating.** Over the next 2–8 epochs, the leading subspace rotates toward
   its final orientation: 30° → 8° from the final subspace, and CKA
   0.70 → 0.97. Retention becomes hazard-dependent: the GRU gating index
   rises 0.07 → 0.36 → 0.57.

## 5. The hazard axis is causally the gate

**State patching (Fig 5D).** Just before the last sample, we replace a
network's state with that of a donor trial. The donor carries the same
Bayesian belief (median |ΔL| = 0.12) but comes from the lowest or highest
hazard quartile.

- In all 30 final networks at σ = 1, the donor's hazard sets the sign of
  retention: low-hazard donors give +0.31 to +0.32, high-hazard donors
  −0.31 to −0.33. A Bayesian observer patched the same way gives +0.42 and
  −0.35. In that observer, the donor's joint posterior over state and hazard
  is carried into the last update.
- The same swap has no effect in stage-1 GRUs (≤ 0.01), only a small one in
  stage-1 LSTMs and RNNs (≤ 0.1), and none in `lastev_joint` networks.
- The effect persists at σ = 2 (GRU and LSTM ±0.33; RNN about ±0.19; Bayes
  +0.49/−0.35) and at
  σ = 3 (GRU +0.09/−0.17; Bayes +0.38/−0.25). At σ = 3 the hazard head never learns.

**Imposing a hazard value (Fig 5E).** In GRUs and LSTMs we overwrite the
decoded hazard with a fixed value h* at every step, by moving the state along
the hazard encoding axis. Retention then tracks the value an ideal observer
would show if told h*:

| h* | 0.2 | 0.35 | 0.5 | 0.65 | 0.8 |
|---|---|---|---|---|---|
| GRU | +0.24 | +0.13 | +0.02 | −0.12 | −0.27 |
| ideal observer told h* | +0.28 | +0.13 | 0.00 | −0.13 | −0.27 |

**Clamping the hazard subspace** to its mean removes the gating (GRU q1/q4
0.29/−0.34 → −0.04/−0.12). The network reverts to last-evidence-like
accuracy: 0.83, against 0.831 for the last-evidence rule.

In vanilla RNNs, linear steering has no effect. Their hazard code is not
captured by linear encoding axes, but state patching shows that the gate is
in the state.

## 6. What changes in the weights and gates

We tracked three mechanistic quantities across 46 checkpoints of every joint
network at σ = 1, aligned to each run's hazard transition (Fig 9;
`results/mechanism/sigma_1/RESULTS.md`).

**The recurrent weight change gains components at promotion.** Gradient
descent changes the recurrent weights of gated networks in a few directions.
In the GRU and LSTM, the top three singular components of ΔW = W(t) − W(0)
hold 83% and 85% of its squared norm.

- The first epoch adds one large component that reads the belief.
- The second and third components grow during incubation and rise steeply
  at promotion. In the GRU, s2 reaches half its rise 0.5 epochs before hazard
  becomes decodable (p = 0.047) and 3.5 epochs before gating (10/10 seeds).
  In the LSTM it does so 1.25 epochs after decodability (9/10) and 1 epoch
  before gating.
- The direction of the updates also turns. Until about two epochs before the
  transition, the hazard encoding axis is nearly absent from the top input
  directions of the weight increments (cos² < 0.1). It then rises to about
  0.8 within an epoch and stays there.
- The vanilla RNN is different. Its weight change is high-rank: the top three
  components hold 45% of the squared norm, and all singular values rise
  together at promotion. This fits its nonlinear hazard code (Section 5).

**In the GRU, the reset gate is the hazard gate.** Hazard is read by the reset
gate (cos² 0.84 between the hazard axis and that block's top three input
directions) and by the recurrent candidate weights (0.70). It is not read by
the update gate (0.01), which reads the belief (0.91). To test which gate does
the gating, we measured a local version of retention: the report's response,
through one item cycle, to a shift of the belief along its encoding axis,
in units of its response to one llr unit of new evidence. This local
retention reproduces the behavioural pattern (GRU +0.16 at low hazard, −0.14
at high hazard), at about half the behavioural amplitude. Then we replaced
one gate's values by their per-unit mean, which removes its dependence on the
state.

- Clamping the reset gate removes about 80% of the hazard dependence, and the
  high-hazard inversion disappears (q1 − q4 from 0.29 to 0.06; q4 +0.04).
- Clamping the update gate leaves most of it (0.23).
- Almost none of the belief is carried by the update gate's copy path z ⊙ h.

The GRU therefore implements the hazard × belief interaction inside the
candidate, as r(hazard) ⊙ W·h, where the reset gate scales how much of the
old belief enters the new state and with what sign.

**In the LSTM, the forget and output gates read hazard** (cos² 0.81 and 0.70),
and the gating is shared between them. Clamping either halves the hazard
dependence, and holding all gates fixed removes 77%.

**Without hazard supervision the gate changes.** In report-only GRUs, the
hazard dependence of retention is weaker (q1 − q4 0.23) and is carried mostly
by the update gate. Clamping z leaves 0.08, clamping r leaves 0.14, and the
reset gate reads hazard less (cos² 0.35). In these networks, too, the second
weight component appears before hazard becomes decodable (GRU 3 epochs
earlier, 9/10 seeds) and long before gating. Which gate implements hazard
gating therefore depends on the training signal.

In networks trained to report the last sample, the GRU reset gate still
partly reads hazard (cos² 0.54), but retention stays flat. Reading hazard into
a gate is not enough without a report target that rewards it.

**Spectrum.** The item-cycle Jacobian develops a few slow eigenvalues over a
contracting bulk, as in theory for trained networks (Rivkind & Barak 2017).
Promotion, however, is not the arrival of a single new eigenvalue.

- In the GRU, λ1–λ3 approach 1 together at promotion. λ1 stays at 1, while
  λ2 and λ3 relax to 0.92 and 0.83.
- In the LSTM and RNN, λ1 rises to 0.95–1.0 after promotion while λ2 and λ3
  decline.

## 7. A hazard representation is necessary but not sufficient

**`lastev_joint` networks** are trained to report the last sample and to
predict hazard.

- They learn hazard (full-state R² 0.95), develop the hazard slow mode and
  expand their state space (GRU participation ratio 2.4 → 5.1).
- They never gate: q4 retention −0.02, and patching has no effect.

**Report-only training.**

- GRUs and LSTMs reach partial gating without hazard supervision (q4 −0.25 and
  −0.30) together with an emergent hazard representation.
- The vanilla RNN reaches q4 −0.11 with almost no hazard representation
  (R² 0.28) (Fig 8).

**Hazard-only training.** The vanilla RNN does not learn hazard on its own
(0/10 seeds), but does when trained jointly (10/10). Here, the report objective
scaffolds the hazard representation.

The hazard-only GRU learns in two steps: a plateau at about 0.62 accuracy
(epochs 2.5–6), then 0.82. The task is symmetric under flipping the sign of
all evidence, so a correct hazard readout must be too. We split the hazard
logit into a part that is symmetric under this flip and a part that is
antisymmetric (`results/hazard_plateau/RESULTS.md`).

- **On the plateau (epoch 4, 9 seeds):** 53–61% of the logit's variance is
  antisymmetric. It tracks the signed evidence sum (Spearman ρ ≈ −0.7),
  which carries no hazard information. Only the symmetric part is a weak
  switch count (ρ = 0.28–0.61 with the number of sign changes). Accuracy is
  therefore lopsided: 0.62 when the summed evidence is positive, 0.57 when
  it is negative.
- **Leaving the plateau:** the antisymmetric share falls below 0.2 at the
  same checkpoint as accuracy passes 0.72 in 6/10 seeds, and 0.5–1 epoch
  earlier in the rest. In final networks it is 0.01, and the logit is a clean
  switch count (ρ = 0.91; 0.98 with the Bayes hazard).

The plateau is therefore not a cruder hazard strategy. The hazard readout is
still entangled with the belief axis, and the second step separates the two.

## 8. Robustness across noise

The two stages hold across noise levels, and the hazard-blind stage changes as
predicted (Fig 3; `results/stage_order/RESULTS.md`).

- **σ = 2.** Hazard-blind carry-over (q1 > 0.1) comes 2–17 epochs before gated
  inversion in every architecture: GRU at epochs 4.75 → 9.5 (10/10 seeds), LSTM
  4.25 → 6.75 (8/10), RNN 3.25 → 21 (8/8 that invert). Final GRU and LSTM q1/q4
  are +0.30/−0.33 and +0.29/−0.33. The vanilla RNN gates only partly
  (+0.18/−0.16), and only 5/10 RNNs reach hazard R² > 0.5.
- **σ = 3.** Hazard prediction is close to impossible: Bayes reaches 0.55 and
  the networks stay at chance. Final full-state hazard R² is 0.31 (GRU), 0.26
  (LSTM) and 0.04 (RNN), with none of it in the top-2 PCs. Still, networks
  integrate from about epoch 13, and their final high-hazard retention is
  negative: −0.16 for GRU and LSTM, −0.11 for RNN. State patching still
  flips the sign of retention: GRU +0.09 with low-hazard donors and −0.17
  with high-hazard donors, against +0.38/−0.25 for Bayes. A weak hazard trace
  outside the leading dimensions is therefore enough to gate, but the
  networks under-gate relative to Bayes, mostly by keeping too little of the
  old belief when hazard is low.

## 9. Robustness to learning rate and width

Three seeds per architecture were trained at σ = 1 with each of four changes
(Methods): learning rate 10⁻³ or 10⁻⁴, and 64 or 256 units. The sequence is
unchanged (`results/robust/RESULTS.md`).

- **Order.** In all 39 runs that gate, hazard becomes decodable before or at
  gating.
- **Stage 1.** It is hazard-blind in every variant: GRU and LSTM retention is
  ≈ 0 in every quartile.
- **Final networks.** They reach Bayes-like retention profiles (final q4
  −0.29 to −0.39).
- **Timing differs.** Vanilla RNNs are the most sensitive: only 1 of 3 gates
  within 30 epochs at learning rate 10⁻³. They also show a brief uniform
  negative carry-over early at 10⁻⁴. We exclude it with a stricter gating
  criterion: q4 < −0.2 and q1 > 0.05. At σ = 1 this criterion gives the same
  event times as the original one.

## 10. Without labels, hazard comes first

Is the hazard-blind stage a property of the inference problem, or of our
training targets? We trained networks with no state or hazard labels at all
(Fig 10; `results/nextev/sigma_1/RESULTS.md`; 3 architectures × 10 seeds).

- **Objective.** After each item, the network predicts the next sample: its
  logit sets the weights of a two-Gaussian mixture density, and the loss is
  that density's negative log. The optimum is the Bayesian predictive
  log-odds.
- **Readout.** In the main variant the prediction is read just before the next
  sample arrives. A variant that reads it at the current item gives the same
  sequence, more slowly.
- **Measures.** We regress the network's prediction on two terms of the
  linearised Bayesian prediction: the newest sample, (1 − 2h)·llr_k, and the
  older evidence after the hazard transform, (1 − 2h)·prior_k. Each weight is
  expressed relative to the Bayesian observer's own (1 = Bayes).

Here a hazard-blind solution is worthless. Because hazard is uniform on
(0, 1), the direction of the best prediction depends on whether h is above
0.5. Accordingly, the networks never pass through a hazard-blind stage.

- **Plateau.** Within 1.5–2.5 epochs, GRUs and LSTMs represent hazard
  (R² > 0.5) and use hazard-transformed older evidence (weight about
  0.65 of Bayes); the two thresholds are crossed together (median lag 0). On
  this plateau the prediction correlates 0.71–0.72 with the Bayesian one.
- **The newest sample comes last.** Its weight stays at 0.12–0.16 of Bayes
  during the plateau. Then it jumps abruptly to 0.95–0.98, at epoch 6.5 in
  GRUs and LSTMs, 4–5 epochs after hazard became decodable (10/10 seeds).
  Across this jump, hazard R² rises from about 0.65 to 0.94.
- **Final networks.** GRU and LSTM predictions correlate 0.95–0.96 with Bayes.
  Their loss is within 0.003 of the Bayesian optimum, which itself is only
  0.037 below an uninformed predictor.
- **Vanilla RNNs** follow the same order more slowly: the newest sample joins
  at epoch 14, and they finish further from Bayes (correlation 0.90).

**Higher noise** (`results/nextev/RESULTS_noise.md`). At σ = 2 and 3 the
best possible prediction gains only 0.0034 and 0.0003 nats per item over an
uninformed one (0.037 at σ = 1), and the networks stay further from Bayes:
correlation 0.89 at σ = 2 and 0.79–0.82 at σ = 3 for GRUs and LSTMs.

- There is again no hazard-blind stage. Hazard-dependent use of older evidence
  comes first, at σ = 2 before hazard is even linearly decodable (by 1.25–2.75
  epochs).
- The newest sample stays under-weighted: 0.39–0.51 of the Bayesian weight at
  σ = 2.
- Vanilla RNNs reach a correlation of 0.85 at σ = 2 without a linearly
  decodable hazard, and mostly fail at σ = 3.

The plateau-then-jump structure therefore survives without labels, but the
order of the pieces reverses. Volatility is learned first and the newest
sample last, because under this objective nothing can be gained before
hazard is known.

## 11. A hazard-blind head start helps; a heuristic head start can trap

Does the hazard-blind stage help or hinder later gating? Before the joint
objective, we trained networks for 5 or 15 epochs on one of two hazard-blind
report tasks, then switched to the joint objective (Fig 11;
`results/pretrain/RESULTS.md`; 10 seeds per condition at σ = 1 and σ = 2).
Each pre-trained network shares its initial weights and data order with a
baseline run of the same seed, so we compare every network with its own
baseline.

- **Stable world.** Report the true state on trials with hazard below 0.2,
  where integrating everything is close to optimal. This produces an
  integrator. Its retention is positive in both hazard quartiles: q1 +0.42
  and q4 +0.22 at σ = 1; q1 +0.9 and q4 +0.35 at σ = 2.
- **Last evidence.** Report the sign of the last sample. This produces the
  heuristic, with conflict-trial accuracy 0.01–0.04.

**Statistics.** Gating onset t_gate is counted in epochs after the switch.
For each comparison we report:
- Δ, the paired difference from the network's own baseline run, as a median
  with a 95% bootstrap CI over seeds;
- a two-sided Wilcoxon signed-rank p, Holm-corrected over the four
  conditions within each architecture.

A network that never gates within 30 epochs is ranked after every network
that does. The Δ values for such networks are therefore lower bounds.

| Δt_gate (epochs) | GRU | LSTM | vanilla RNN |
|---|---|---|---|
| **σ = 1: baseline onset** | 10.0 | 5.5 | 11.5 |
| stable world, 5 ep | −4.25 [−5.5, −3.0] ** | −2.5 [−2.75, −2.0] ** | −2.25 [−4.5, +0.75] |
| stable world, 15 ep | −7.0 [−7.5, −6.0] ** | −3.25 [−4.5, −2.25] ** | −4.0 [−6.0, +1.0] |
| last evidence, 5 ep | −3.0 [−4.0, −2.25] ** | +1.5 [0, +3.0] * | ≥ +18 [+6, +21] * (5/10) |
| last evidence, 15 ep | −2.5 [−3.25, −0.5] | ≥ +19 [+15.5, +25.5] ** (7/10) | never (0/10) |
| **σ = 2: baseline onset** | 9.5 | 8.75 | 23.0 (7/10) |
| stable world, 5 ep | −2.25 [−3.75, −1.5] ** | −1.25 [−3.25, 0] | −1.5 [−11, +4] |
| stable world, 15 ep | −4.0 [−4.5, −2.5] ** | −2.25 [−3.5, −1.0] * | −8.5 [−18.75, −5.0] |
| last evidence, 5 ep | +4.25 [+2.5, +5.5] ** | ≥ +22 ** (1/10) | never (0/10) |
| last evidence, 15 ep | ≥ +14.75 [+10, +19.75] ** (8/10) | ≥ +22 ** (1/10) | never (0/10) |

Entries are the median paired Δ with a 95% bootstrap CI. Stars give the
Holm-corrected Wilcoxon p (** < 0.01, * < 0.05). In parentheses is the number
of runs that gate within 30 epochs, where that is below 10/10. Seed counts
and exact p values are in `results/pretrain/RESULTS.md`.

**An integrator head start speeds up gating.** At σ = 1, all 20 GRUs and
all 20 LSTMs start gating earlier than their own baseline runs. At σ = 2,
19 of 20 GRUs and 16 of 20 LSTMs do. The vanilla RNN shows the same trend,
but less reliably (Holm p 0.06–0.25).

The integrator is not kept as it is. Within half an epoch of the switch, its
retention collapses in both hazard quartiles (GRU, σ = 1: q1 0.42 → 0.08).
But it starts with hazard partly decodable (R² 0.25–0.45, a by-product of
integrating), and the gated solution forms faster from there.

**A heuristic head start helps only where it matches ordinary stage 1.**

- **σ = 1, GRUs.** Here the last-evidence rule is what GRUs and LSTMs learn on
  their own during the plateau. Five epochs of it speed up GRU gating
  (10/10 seeds) and delay LSTM gating by only 1.5 epochs.
- **σ = 1, longer training on it.** It becomes a trap: LSTMs gate at least
  19 epochs late, and no vanilla RNN learns hazard or gating within 30 epochs.
- **σ = 2.** Here ordinary stage 1 is a leaky integrator, and even 5 epochs
  on the last-evidence rule are harmful. GRUs gate 4.25 epochs late
  (10/10 seeds). At either duration, only 1 of 10 LSTMs and none of the
  vanilla RNNs gate at all. Of these 40 networks, only 6 ever represent
  hazard (R² > 0.5), none before epoch 18.

Every network that gates reaches its baseline's final retention
(q1 0.24–0.33, q4 −0.24 to −0.36). Pre-training changes when gating
arrives, not what it becomes.

Not all hazard-blind solutions are equal. An integrator is a stepping stone
to gating at both noise levels. Holding the last-evidence rule, which carries
no hazard signal, is a trap unless it is held briefly and is what the network
would have learned anyway.
