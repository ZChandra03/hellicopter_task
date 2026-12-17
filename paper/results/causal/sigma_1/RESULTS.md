# Causal tests of the hazard axis (sigma = 1)

Scripts: `scripts/causal_tests.py` and `scripts/analyze_causal.py`.

Outputs:

- `causal_<stage>_<objective>.csv`: one row per run × condition.
- `causal_summary.csv`: medians over 10 seeds, with paired Wilcoxon p against
  no intervention.
- `causal_joint.png`, `causal_lastev_joint.png`: figures.
- `fixed_hazard_observer_retention.csv`: the reference curve.

## Method

For each run I take the final checkpoint; for controls, also the stage-1
checkpoint. On 2,000 *training* trials, using states at every timestep, I fit:

- the **hazard subspace**: encoding axes obtained by regressing the state on
  the Bayes hazard mean, its square and the hazard sd (3 dims,
  orthonormalised);
- the **belief subspace**: encoding axes for clipped log-odds, |log-odds| and
  P(+) (3 dims);
- the univariate hazard encoding axis, and a ridge decoder of the hazard
  mean.

The validation trials are then replayed step by step. After every update, one
of these interventions is applied:

- **clamp X:** the state's component in subspace X is fixed to its mean over
  trials at that timestep.
- **clamp random:** the same for 3 random directions in the top-10 PC span.
- **clamp random, orthogonal:** as above, but orthogonal to the hazard and
  belief subspaces (3 draws averaged).
- **set h\*:** the state is moved along the hazard encoding axis so that the
  decoded hazard equals h\* at every step.

Readouts:

- report accuracy;
- accuracy on conflict trials (where the last evidence is misleading);
- hazard-head accuracy;
- retention of the previous Bayes belief: overall (`retain_all`) and in the
  lowest (q1) and highest (q4) hazard quartile.

## Results

All numbers are medians over 10 seeds. "p" is paired Wilcoxon against no
intervention; 0.002 means 10/10 seeds.

### 1. Imposing a hazard value sets the gating, as an observer told that hazard would

In the final joint networks, imposing decoded hazard h\* at every step moves
overall retention of the old belief monotonically, from keeping it to
inverting it. The reference row is an ideal observer that is *told* the
hazard is h\*, analysed with the same regression.

| h\* | 0.2 | 0.35 | 0.5 | 0.65 | 0.8 |
|---|---|---|---|---|---|
| GRU | +0.24 | +0.13 | +0.02 | −0.12 | −0.27 |
| LSTM | +0.24 | +0.08 | −0.04 | −0.15 | −0.28 |
| observer told h\* | +0.28 | +0.13 | 0.00 | −0.13 | −0.27 |

All conditions differ from no intervention at p = 0.002, except the LSTM at
0.8 (p = 0.027).

- The network's gating follows the imposed hazard almost exactly as the
  normative computation would.
- High-hazard retention (q4) goes from +0.17 (h\* = 0.2) to −0.33 (h\* = 0.8)
  in the GRU. Low hazard makes the network keep the old belief even on
  trials whose true hazard is high.
- Report accuracy falls a little (0.855 → 0.81–0.84), because the imposed
  hazard is wrong for most trials.
- The hazard head drops to chance, since it now reads a constant.

### 2. Clamping the hazard subspace abolishes gating

| final, joint | q1 retention | q4 retention | conflict acc | report acc |
|---|---|---|---|---|
| GRU, none | +0.29 | −0.34 | 0.31 | 0.855 |
| GRU, clamp hazard | −0.04 | −0.12 | 0.12 | 0.828 |
| GRU, clamp random, orthogonal | +0.28 | −0.21 | 0.27 | 0.850 |
| LSTM, none | +0.29 | −0.34 | 0.31 | 0.854 |
| LSTM, clamp hazard | +0.01 | −0.10 | 0.14 | 0.832 |
| LSTM, clamp random, orthogonal | +0.20 | −0.24 | 0.26 | 0.844 |

Clamping hazard to its mean, which is about 0.5, removes the
hazard-dependence of retention. The network falls back to a nearly
memoryless, last-evidence-like report (report accuracy 0.83 ≈ last evidence
0.831), and its conflict-trial accuracy drops to 0.12–0.14.

- Specificity is partial. Clamping 3 random directions orthogonal to the
  hazard and belief subspaces costs less (q4 −0.21 to −0.24), but not
  nothing.
- Clamping 3 random directions in the top-10 PC span is as damaging as the
  hazard clamp. In these low-dimensional networks, any 3 of the top 10 PCs
  overlap heavily with the task variables.
- Clamping the belief subspace also removes retention (q1 ≈ 0): with no
  carried-over belief, there is nothing to gate.

### 3. Controls: the hazard axis only matters once gating exists

**Stage-1 networks** (heuristic checkpoint, joint objective). Neither clamping
hazard nor imposing h\* changes retention.

- GRU: q4 retention stays at 0.00 for every condition; q1 0.01–0.02.
- LSTM: q4 retention −0.08 to −0.10.

The report does not read the hazard signal yet. This is the "incubation"
phase.

**`lastev_joint` networks** (final checkpoint). Their report is trained on
the last evidence.

- Imposing h\* sends the *hazard head* to chance (0.82 → 0.50 in GRU and
  LSTM), so the axis is causal for hazard behaviour.
- Retention stays at about 0 for every condition (|q4| ≤ 0.04).

So hazard is represented and read out, but it never gates the belief. This
is the necessity result from the state-space analysis, now confirmed by
intervention.

### 4. Vanilla RNN: inconclusive with linear interventions

- Moving the RNN state along its hazard encoding axis changes neither
  retention nor the report. The hazard head's logit changes by only about
  0.14, and retention stays within 0.02 of baseline.
- Random clamps orthogonal to the hazard and belief subspaces abolish
  gating (q4 −0.31 → −0.01).

The RNN's hazard and belief code is not captured by linear encoding axes. Its
saturated tanh units with a low-variance belief direction fit this. A
non-linear intervention, such as patching states from trials with a different
hazard, is the next step for the RNN.

## Summary for the paper

In GRUs and LSTMs, the hazard axis that is promoted at the transition is
*causally* the gate. Imposing a hazard value reproduces, quantitatively, the
retention an observer would show if told that hazard. Removing it turns the
network back into a hazard-blind, last-evidence reporter. The same axis has
no effect on the report in stage-1 networks or in networks trained to report
the last evidence.
