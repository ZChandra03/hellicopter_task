# Latent-circuit fits: how many units are needed at each stage (sigma = 1, joint)

Scripts: `scripts/fit_latent_circuits.py` (method `pc`) and `scripts/analyze_circuits.py`.
Outputs: `latent_circuits.csv` (one row per fit), `circuit_summary.csv`, and
`circuit_size_joint.png`.

## Method

The teacher is a trained network at one of three stages, chosen per run:

- **heuristic:** 1 epoch before t20 of hazard accuracy;
- **transition:** at t50;
- **final:** epoch 30.

At each stage I fit a k-unit GRU to the teacher, using the same inputs. A
linear map takes the GRU's hidden state to the teacher's top-k PC coordinates,
and the fit minimises the error on those coordinates at all 96 timesteps.
Training uses 6,000 trials; evaluation uses the 1,500 validation trials.

To check agreement, I map the circuit's final latent state back into the
teacher's state space. I then pass it through the teacher's own report and
hazard heads and compare signs with the teacher's outputs. This is agreement
with the **teacher**, not with the truth.

Settings: k = 1, 2, 3, 4, 6; seeds 0–4; values are median [IQR] across seeds.

## Results

| | heuristic | transition | final |
|---|---|---|---|
| GRU, report agreement, k = 1 | **0.995** | 0.75 | 0.86 |
| GRU, report agreement, k = 3 | 0.990 | 0.98 | 0.94 |
| GRU, report agreement, k = 4 | 0.997 | 0.985 | **0.963** |
| GRU, hazard agreement, k = 4 | 0.89 | 0.92 | 0.95 |
| GRU, PC-trajectory R², k = 3 | 0.94 | 0.91 | 0.92 |
| LSTM, report agreement, k = 2 | **0.956** | 0.54 | 0.69 |
| LSTM, report agreement, k = 6 | 0.99 | 0.95 | **0.89** |
| RNN, report agreement, k = 1 | **0.953** | 0.52 | 0.51 |
| RNN, report agreement, k = 6 | 0.99 | 0.97 | **0.94** |
| RNN, hazard agreement, k = 6 | 0.90 | 0.83 | 0.95 |

- **Heuristic stage: one unit is enough** (two for the LSTM, whose state
  `[h, c]` puts a non-report direction on PC1). A 1-unit GRU reproduces the
  report computation in GRU and RNN teachers with ≥ 95% agreement.
- **Bayesian stage:**
  - The GRU needs 3–4 units. That matches the 4 PCs that confined rollouts
    need (`../../statespace/sigma_1/RESULTS.md`).
  - The LSTM and RNN need about 6 units when the circuit is tied to the top-k
    PCs. Their belief direction carries little variance, so the top 2–4 PCs
    hold hazard and the report-irrelevant variance, but not the belief. The
    projection controls agree: the teacher's own state projected onto its top
    3 PCs reproduces the LSTM report on only 63% of trials.
  - So, measured in **PC-aligned** units, the size of the Bayesian solution
    depends on the architecture: 3–4 for GRU, about 6 for LSTM and RNN. The
    variance-ordered basis therefore overstates how complex the LSTM/RNN
    solution is.
- **Transition stage:** 1–2 units fail (report agreement 0.54–0.75) while 3+
  succeed. The transition state is already more than a line, which fits the
  "promotion" of a hazard axis before gating is complete.

## Learned-embedding variant (tried, not used)

I also fitted circuits with a learned orthonormal embedding Q, in the style of
Langdon and Engel's latent circuits. Q was chosen by state reconstruction plus
matching the teacher's outputs (`distill.embedded_circuit_fit`). On GRU and
LSTM seed 0, final stage, k = 2–3:

- The report is reproduced: 0.93–0.95 agreement.
- Hazard is not, whatever the output weight (agreement 0.58–0.68), even
  though projecting the teacher onto the learned Q supports hazard (0.86–0.98).

When the circuit gets no dense state supervision along the hazard direction,
it stalls on a hazard plateau. This repeats the output-only distillation
failure and echoes the plateau seen during network training. A fix (for
example, starting from the PC fit) is left for later.
