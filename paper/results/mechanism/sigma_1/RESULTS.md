# Mechanism over training, σ = 1 (directions 1, 4 and 5 of LIT_NOTES.md)

Code:
- `scripts/extract_mechanism.py`: per-checkpoint quantities.
- `scripts/analyze_mechanism.py`: events, summary and figure.
- `scripts/gate_clamp.py`: gate interventions in the final networks.

Data:
- Joint and `lastev_joint` objectives, 3 architectures × 10 seeds.
- 46 checkpoints per run: every 0.5 epoch to epoch 15, then every epoch.
- Event times t_hazard and t_gate come from `../../stage_order/stage_order.csv`.

Outputs:
- `RESULTS_auto.md`: all numbers.
- `events.csv` and `final.csv`.
- `gate_clamp.md`.
- Figure `mechanism_aligned.png`: medians and IQR over seeds, aligned to t_hazard.

Numbers are medians [IQR] over 10 seeds. Lags are paired within-run differences
with Wilcoxon p (n = 10).

## Measures
- **Weight change.** ΔW(t) = W_hh(t) − W_hh(0).
  - Its singular values s1, s2, s3.
  - Whether the hazard *encoding* direction lies in the span of the top three
    input-side (right) singular vectors (cos²). The encoding direction is the
    state displacement per unit of Bayes hazard, h-part, taken from the final
    network.
  - The same for the *increment* of the weights between consecutive analysed
    checkpoints. This increment is the accumulated, Adam-preconditioned update
    over that half-epoch.
- **Local retention, in b/a units.** For sampled (trial, item) pairs, the
  report logit's response to a one-unit shift of the belief along its encoding
  direction, carried through one item cycle (4 null steps and the next item).
  It is divided by the logit's response to one llr unit of that item, which
  makes it a local, per-trial version of the behavioural b/a. Reported in the
  lowest and highest quartiles of the Bayes hazard.
  - Its absolute size is about half the behavioural b/a: GRU +0.16/−0.13
    against +0.30/−0.27. The sign pattern and the hazard dependence are the
    same.
  - "Gates fixed": gate values are held at their operating point, but their
    dependence on the state is removed.
- **Jacobian of the item cycle.** Its eigenvalue moduli at 40 states:
  - λ1–λ3;
  - the bulk, measured as the 90th percentile of |λ|.
- **Gate clamp.** In the final networks, one gate is replaced by its per-unit
  mean over the sampled cycles. This removes the gate's dependence on hazard
  and belief but keeps its average level.

## Results

### 1. Recurrent weight change: a second component at promotion, then hazard-directed updates

**GRU.**
- The first epoch puts a large component (s1) into ΔW that reads the belief
  (the top-3 span contains 0.88 of the belief direction).
- s2 and s3 grow during incubation and rise steeply at promotion. s2 reaches
  half of its rise at t_rank2 = 7.0 [6.5, 7.0], against t_hazard = 7.5. That
  is 0.5 epochs earlier (positive in 1/10 seeds, zero in 2/10, p = 0.047), and
  3.5 epochs before gating (10/10, p = 0.002).
- The update direction turns abruptly at promotion. Until about two epochs
  before t_hazard, the hazard axis is almost absent from the top three input
  directions of the weight increments (cos² < 0.1). It then rises steeply to
  about 0.8 within one epoch after t_hazard and stays there. The 0.3 crossing
  coincides with t_hazard (lag 0.0, p = 0.81).
- **No sign that the weights "pre-orient" during most of incubation.** The
  updates start to read the hazard axis only in the run-up to promotion.

**LSTM.** The same picture, slightly shifted:
- t_rank2 is 1.25 epochs *after* t_hazard (9/10 seeds, p = 0.006) and 1.0
  before t_gate (p = 0.023).
- The increment aligns with hazard at t_hazard + 0.5.
- In the LSTM the hazard axis also ends up in the top three directions of the
  *total* ΔW (0.79). In the GRU it does not (0.02): there the total change is
  dominated by the large belief-reading z-block component.

**Vanilla RNN.**
- The weight change is not low-rank: stable rank 5.3, and the top three
  components hold only 45% of ‖ΔW‖² (GRU 83%, LSTM 85%).
- All singular values rise together at promotion (t_rank2 − t_hazard = 0.0).
- Increment alignment with the hazard axis stays weak (≈ 0.3).
- So the low-rank learning picture (Schuessler et al. 2020) describes the gated
  networks well but the vanilla RNN poorly. This fits our earlier finding that
  the RNN's hazard code is nonlinear and cannot be steered along one axis.

**Which blocks read hazard** (final networks; cos² of the final hazard axis
with the block's top three input directions):

| arch | gate block | cos² hazard | cos² belief |
|---|---|---|---|
| GRU | reset r | 0.84 [0.57, 0.86] | 0.69 |
| GRU | update z | 0.01 [0.01, 0.02] | 0.91 |
| GRU | candidate n | 0.70 [0.67, 0.71] | 0.70 |
| LSTM | input i | 0.21 [0.09, 0.61] | 0.15 |
| LSTM | forget f | 0.81 [0.79, 0.82] | 0.39 |
| LSTM | cell g | 0.24 [0.12, 0.53] | 0.69 |
| LSTM | output o | 0.70 [0.64, 0.75] | 0.14 |

- In the GRU, hazard is read by the reset gate and by the recurrent candidate
  weights, the two factors of the candidate term r ⊙ (W_hn h). The update gate
  reads only the belief.
- In the LSTM, hazard is read by the forget and output gates.

### 2. Gates: which gate implements hazard gating

Local retention in the final joint networks:

| arch | condition | low hazard | high hazard | q1 − q4 |
|---|---|---|---|---|
| GRU | intact | +0.16 | −0.14 | 0.29 |
| GRU | gate dependence removed (gates fixed) | +0.13 | −0.04 | 0.17 |
| GRU | direct path z ⊙ h only | +0.02 | +0.01 | 0.01 |
| GRU | reset gate r clamped to its mean | +0.11 | **+0.04** | **0.06 [0.05, 0.08]** |
| GRU | update gate z clamped to its mean | +0.18 | −0.05 | 0.23 [0.21, 0.24] |
| LSTM | intact | +0.12 | −0.17 | 0.29 |
| LSTM | gate dependence removed (gates fixed) | +0.02 | −0.06 | 0.07 |
| LSTM | input gate clamped | +0.09 | −0.14 | 0.23 |
| LSTM | forget gate clamped | +0.05 | −0.09 | 0.15 |
| LSTM | output gate clamped | +0.04 | −0.09 | 0.14 |
| RNN | intact | +0.12 | −0.13 | — |

- **GRU: the reset gate is the hazard gate.**
  - Clamping r removes about 80% of the hazard dependence of retention, and
    high-hazard retention becomes positive: no inversion.
  - Clamping the update gate z leaves most of it (0.23 of 0.29).
  - Belief is carried almost entirely through the candidate path. The
    "remember" path z ⊙ h carries almost none of it.
  - So the GRU implements the multiplicative hazard × belief interaction as
    r(hazard) ⊙ W_hn·(belief) inside the candidate.
- **LSTM: the hazard dependence is spread over gates.**
  - No single clamp removes it. The forget and output gates each remove about
    half.
  - Holding all gate values fixed removes 77% [64, 79].
- **Vanilla RNN.** There are no gates, and the hazard dependence must come from
  the tanh gain. Here retention is not decomposed.
- **Linear decodability of gate values is uninformative.** In both gated
  architectures every gate vector linearly encodes hazard and belief
  (R² ≥ 0.92). Only the interventions separate the gates.
- **Controls (`lastev_joint`).** These networks never gate, and their local
  retention is flat (q1 − q4 = −0.03). Yet in the GRU the reset gate still
  partly reads hazard (cos² 0.54). Reading hazard into a gate is therefore not
  enough: the report target must make it useful.

### 3. Jacobian spectrum

- **GRU.**
  - Before promotion, λ1–λ3 of the item-cycle map rise together toward 1. At
    promotion all three approach 1, and the bulk briefly expands (90th
    percentile 0.53).
  - Afterwards λ1 stays at 1.00 (the belief/hazard memory), λ2 settles at 0.92
    and λ3 at 0.83, while the bulk contracts back to 0.37.
- **LSTM and RNN.**
  - λ1 rises to about 0.95–1.0 after promotion, while λ2 and λ3 *decrease*:
    LSTM 0.48 and 0.43, RNN 0.66 and 0.55.
  - The bulk shrinks over training (LSTM 0.11, RNN 0.02).
- **Controls.** The `lastev_joint` GRUs end with *more* slow modes than the
  joint GRUs (λ2 0.98, λ3 0.96), consistent with persistent but unused hazard
  memory.

**Interpretation.**
- The prediction from Rivkind & Barak (2017) holds only loosely. Training does
  separate a few outlier eigenvalues from a contracting bulk. But promotion is
  not the appearance of exactly one new outlier: in the GRU several modes
  become slow together and then relax, and in the LSTM and RNN the outliers
  exist before promotion.
- The event "λ2 > 2 × bulk" (t_out2 in `RESULTS_auto.md`) is not used. Because
  the bulk shrinks, it fires early and counts many eigenvalues in the LSTM and
  RNN.

## Summary for the paper
1. **Promotion is a weight-space event in gated networks.** The second and
   third components of the recurrent weight change grow at promotion. The
   weight updates turn abruptly toward reading the hazard axis at t_hazard,
   and not earlier during incubation.
2. **In the GRU, hazard gating is implemented by the reset gate**, which
   multiplies the recurrent input to the candidate. The update gate carries
   belief. In the LSTM, the forget and output gates share the job.
3. **The vanilla RNN learns with a high-rank weight change**, consistent with
   its nonlinear hazard code.
4. **The spectrum changes are consistent with a few slow outliers over a
   shrinking bulk**, but promotion is not "one new eigenvalue".

## Addendum: report-only networks (no hazard supervision)

Added for comparison:
- `extract_mechanism.py --objective report`;
- `gate_clamp.py --objective report`, with output in `gate_clamp_report.md`.

### Weight change and timing
- **GRU.** The second weight component appears at epoch 10.0 [10.0, 10.5].
  That is 3 epochs before hazard becomes decodable (9/10 seeds earlier,
  p = 0.012) and 15 epochs before gating (9/10 seeds gate).
- **LSTM.** It appears 1.75 epochs before decodability (p = 0.062) and 13.5
  before gating.
- **Vanilla RNN.** It never represents hazard (R² ≤ 0.5), and its local
  retention stays flat.

### Gates
Without a hazard target, the GRU's hazard dependence is weaker. It is also
routed differently: the reset gate reads hazard less (cos² 0.35, against 0.84
in joint networks), and the update gate takes part.

| arch | clamped gate | low hazard | high hazard | q1 − q4 |
|---|---|---|---|---|
| GRU | none | +0.19 | −0.07 | 0.23 |
| GRU | reset r | +0.20 | +0.04 | 0.14 |
| GRU | update z | +0.11 | +0.03 | 0.08 |
| LSTM | none | +0.05 | −0.16 | 0.23 |
| LSTM | input i | +0.03 | −0.14 | 0.18 |
| LSTM | forget f | +0.01 | −0.09 | 0.11 |
| LSTM | output o | +0.02 | −0.13 | 0.15 |

### What this shows
- **Which gate implements hazard gating depends on the training signal.**
  With hazard supervision it is the GRU's reset gate. Without it, in the
  report-only GRUs, the update gate carries most of the hazard dependence of
  retention.
- **The LSTM forget gate takes part in both cases.**
- **In both objectives, the weight change gains its second component before
  gating.**
