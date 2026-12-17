# Heuristic-stage vs Bayesian-stage state space, sigma = 1

> **Framing (2026-12-17).** The paper's headline is now "hazard-blind
> integration → hazard-gated inference". In this file the *heuristic stage*
> is the σ = 1 case of stage 1, the hazard-blind integrator, which here is
> essentially the last-evidence rule. The marker of hazard-gated inference is
> **negative retention in the top hazard quartile** (q4), not the gating index
> or the prior weight alone (see Caveats). Stage order per run, across σ, is
> in `../../stage_order/`.


Data: the same 120 runs as `../../transitions/sigma_1/`.

- `scripts/extract_statespace.py` analyses 39 checkpoints per run (every
  half-epoch up to epoch 15, then every 2 epochs) on the 1,500 validation
  trials.
- `scripts/analyze_statespace.py` builds the stage tables, time courses and
  aligned curves.
- `scripts/plot_stage_geometry.py` draws the example pictures.

Files:

- Tables: `stage_table.csv` (per run × stage), `stage_summary.csv`
  (median [IQR] and paired Wilcoxon p over 10 seeds), `aligned_joint.csv`.
- Figures: `stage_profiles_joint.png`, `timecourse_<arch>.png`,
  `aligned_statespace_joint.png`, `stage_geometry_seed0.png`.

**Stages.** The *heuristic stage* is the checkpoint 1 epoch before the
behavioural onset. That onset is t20 of hazard-head accuracy, or for
report-only runs t20 of the report prior weight, with a minimum of epoch 1.
The *Bayesian stage* is the final checkpoint (epoch 30).

**State.** The state is the full dynamical state at every timestep: `h` for
RNN and GRU, `[h, c]` for LSTM. PCA is computed over all trials and all
timesteps.

Values below are median [IQR] over 10 seeds for the joint objective unless
stated otherwise. Every heuristic-vs-Bayesian difference quoted has a paired
Wilcoxon p of 0.002 (10/10 seeds) unless stated otherwise.

## 1. The heuristic stage is a low-dimensional line computation

**Two PCs explain almost all held-out state variance:**

| | GRU | LSTM | RNN |
|---|---|---|---|
| held-out variance, 2 PCs | 0.989 [0.982–0.992] | 0.942 | 0.965 |

**What is decodable from the leading PCs:**

- The report variable is decodable from the first one or two PCs. Bayes
  log-odds from 2 PCs: R² 0.91 (GRU), 0.90 (LSTM), 0.93 (RNN). At this stage
  that is essentially the last evidence.
- Hazard is absent from the top PCs: R² from 2 PCs is about 0.00 in every
  architecture.

**The report computation is one-dimensional.**

- *Confined network:* the network's state is projected onto its top-k PCs
  after every update.
  - GRU: the report is reproduced with k = 1 in 10/10 seeds.
  - LSTM: k = 2.
  - RNN: k = 1–2.
- *Latent-circuit fit:* a fitted 1-unit GRU circuit reproduces 99.5% of the
  GRU's report decisions and R² 0.97 of its PC trajectories (5 seeds).

**There is no hazard gating.** How strongly the network keeps its previous
belief does not depend on hazard: gating index 0.01 (GRU), 0.09 (LSTM), 0.15
(RNN).

## 2. A low-variance hazard trace exists before the transition

Hazard is not in the top PCs during the heuristic stage, but it can be
decoded from the full final state:

| hazard R² from the full state | GRU | LSTM | RNN |
|---|---|---|---|
| heuristic stage | 0.30 [0.27–0.33] | 0.35 | 0.29 |

Aligned to each run's hazard transition (t50), this R² rises steadily before
the transition. In the GRU it is 0.18 at −4 epochs, 0.29 at −2, 0.43 at −1
and 0.60 at 0, while hazard stays out of the top two PCs until −1 epoch. The
hazard variable therefore "incubates" in low-variance dimensions, and is then
**promoted** into a leading dimension abruptly at the transition. Hazard R²
from the top two PCs goes from 0.00 at −1 epoch to 0.44 at 0 and 0.71 at +1
in the GRU; the LSTM and RNN show the same jump.

Untrained networks (epoch 0) give hazard R² ≈ 0.02 (GRU), 0.07 (LSTM) and 0.00 (RNN), so this trace is learned. For the vanilla RNN, it grows under joint training (0.06 → 0.25 over epochs 1–4) but stays at 0.00 under hazard-only training, which never learns. The report objective seems to scaffold the hazard representation in the RNN.

## 3. The Bayesian stage adds a hazard axis that gates the belief

**Dimension.** Two PCs no longer suffice:

| held-out variance | GRU | LSTM | RNN |
|---|---|---|---|
| 2 PCs | 0.747 | 0.656 | 0.600 |
| 3 PCs | 0.928 | 0.802 | 0.829 |

Participation ratio over the full state rises from 2.0 to 4.1 (GRU), 1.6 to
3.4 (LSTM) and 5.2 to 7.4 (RNN).

**Hazard takes a leading axis.** Hazard R² from the top two PCs is 0.94 (GRU),
0.89 (LSTM) and 0.81 (RNN). In the LSTM and RNN the **belief axis is demoted
to low variance**: Bayes log-odds from 3 PCs gives R² 0.22 (LSTM) and 0.19
(RNN). In the GRU it is 0.97, but only once 3 PCs are used; 2 PCs give 0.57.
Variance therefore tracks hazard, while the report-relevant belief lives in a
weaker direction. Variance-based dimension counts mislead here.

**Hazard gating of the carried-over belief.** In each quartile of the
Bayesian hazard estimate, fit the final report logit as
`a·llr(e_K) + b·L_{K-1}`, where `L_{K-1}` is the Bayes belief after item
K−1. The scale-free retention b/a by quartile is:

| | q1 (low hazard) | q2 | q3 | q4 (high hazard) |
|---|---|---|---|---|
| Bayes observer | +0.38 | +0.12 | −0.10 | −0.34 |
| GRU | +0.29 | +0.11 | −0.14 | −0.34 |
| LSTM | +0.29 | +0.11 | −0.17 | −0.34 |
| RNN | +0.27 | +0.12 | −0.13 | −0.31 |

At low hazard the networks carry the old belief forward. At high hazard
(h > 0.5) they **invert** it, expecting a switch, just as the Bayesian
observer does. The gating index (b/a in q1 minus q4) is 0.62 (GRU), 0.65
(LSTM) and 0.58 (RNN), against 0.72 for the Bayesian observer.

**Geometry.** `stage_geometry_seed0.png` shows the final states. In the
heuristic stage the belief is laid out along one line and hazard is not
organised. In the Bayesian stage the hazard estimate runs along a curved
one-dimensional arc; in the LSTM it is clean in PC1–PC3. The belief spreads
out from it like a fan: widely separated ± branches at low hazard, which
collapse and cross at high hazard. The gating is visible as this
hazard-dependent opening of the belief axis.

**Functional dimension.**

- *Latent-circuit fits (GRU, 5 seeds):* the report is reproduced with 93.7%
  agreement by a 3-unit circuit and 96.3% by a 4-unit circuit, against 99.5%
  for 1 unit at the heuristic stage. PC trajectories are fitted with R² 0.92
  (k = 3) and 0.96 (k = 4).
- *Confined rollouts:* the GRU report needs k = 4 PCs, up from 1 (10/10
  seeds). LSTM and RNN need ≥ 6–8 PCs when confined; their output-relevant
  directions are low-variance (see above). LSTM and RNN latent-circuit fits
  are still running.

## 4. How the change forms (event-aligned to the hazard transition)

Medians of the GRU joint runs, by epoch relative to the hazard-accuracy t50:

| | −4 | −2 | −1 | 0 | +1 | +2 | +4 | +8 |
|---|---|---|---|---|---|---|---|---|
| hazard R², full state | 0.18 | 0.29 | 0.43 | 0.60 | 0.80 | 0.88 | 0.93 | 0.94 |
| hazard R², top-2 PCs | 0.00 | 0.00 | 0.00 | 0.44 | 0.71 | 0.82 | 0.90 | 0.92 |
| variance outside heuristic plane | 0.07 | 0.12 | 0.22 | 0.45 | 0.51 | 0.50 | 0.47 | 0.47 |
| angle of top-3 subspace to final (°) | 52 | 47 | 41 | 30 | 19 | 15 | 12 | 8 |
| CKA to final state | 0.61 | 0.62 | 0.64 | 0.70 | 0.83 | 0.91 | 0.96 | 0.97 |
| hazard gating index | 0.01 | 0.01 | 0.03 | 0.07 | 0.19 | 0.36 | 0.48 | 0.57 |
| functional dim. (report) | 1 | 1 | 1 | 3 | 3 | 4 | 4 | 4 |

The "heuristic plane" is the top-2 PC plane at epoch 3. LSTM and RNN follow
the same sequence (see `aligned_joint.csv`). The LSTM's rotation is slower:
26° at +4 epochs. In the RNN, about 45% of the variance already lies outside
the epoch-3 plane before the transition, consistent with its
leaky-integrator start.

There are three phases:

1. **Incubation.** A hazard signal grows in low-variance directions during the
   behavioural plateau.
2. **Promotion.** Within about 1 epoch, hazard becomes a leading axis. Half of
   the state variance leaves the old plane, PR jumps, and hazard accuracy
   rises.
3. **Gating.** Over the next 2–8 epochs the subspace rotates toward its final
   orientation (CKA 0.70 to 0.97). The hazard axis comes to control how much
   of the old belief survives each update. This is when the report becomes
   Bayesian. The gating index reaches half its final value about 2 epochs
   after t50, matching the behavioural lag of the prior weight in
   `../../transitions/sigma_1/RESULTS.md`.

## 5. Controls

- **`lastev_joint` (report trained on last evidence).**
  - Hazard is learned and represented (R² 0.95 from the full state).
  - The state space expands a lot: GRU PR 2.4 → 5.1.
  - The report stays one-dimensional (functional dim. 1 in 10/10 GRU seeds)
    with no gating (gating index 0.04 GRU, 0.06 LSTM, 0.03 RNN).
  - In the GRU, hazard is only partly in the top-2 PCs (R² 0.37).

  So dimension expansion and hazard representation are not enough: the
  gating has to be trained by a report target that needs it.
- **Report-only.**
  - GRU: gating develops (0.53 [0.47–0.54]), hazard enters the top PCs
    (R² 0.72), and the report's functional dimension grows from 1 to 3.
  - LSTM: gating 0.49, hazard R² 0.47.
  - RNN: no gating (0.17 → 0.18, p = 0.77) and almost no hazard
    representation (R² 0.15 → 0.28).
- **Hazard-only.**
  - GRU and LSTM build a hazard axis (top-2 R² 0.94 / 0.89), and the
    belief-like report variable disappears from the top PCs.
  - Vanilla RNN: none (hazard R² 0.00).

## Caveats

- **The gating index alone is confounded by leaky integration.** I simulated
  hazard-blind leaky integrators `z = sum_k lambda^(K-k) llr_k` on the same
  trials and ran the same regression:

  | lambda | gating index | q4 retention |
  |---|---|---|
  | 0.4 | 0.16 | +0.24 |
  | 0.6 | 0.43 | +0.32 |
  | 0.8 | 1.03 | +0.40 |

  A hazard-blind integrator never gives *negative* retention at high hazard.
  The decisive signature is therefore the **sign inversion** in the top
  hazard quartile: q4 retention is −0.34 (GRU), −0.34 (LSTM) and −0.31 (RNN)
  in the networks, against −0.34 for the Bayesian observer. The controls show
  only a weak inversion:

  | control | q4 retention |
  |---|---|
  | `lastev_joint` GRU | −0.02 |
  | `lastev_joint` LSTM | −0.02 |
  | `lastev_joint` RNN | −0.01 |
  | report-only RNN (no hazard representation) | −0.11 |

  So read the magnitude of the q4 inversion, not just its sign. The early
  vanilla-RNN and report-only-RNN gating index of about 0.15–0.18 matches a
  leaky integrator with lambda ≈ 0.4. Gating-index time courses should be
  read together with q4 retention.
- Functional dimension from confined rollouts underestimates fidelity when
  confinement pushes states off-manifold. LSTM and RNN values (6–8) should be
  read with the latent-circuit fits, which are pending.
- Slow-point analysis of the two stages has not been redone on the new
  networks yet. The phase-5 seed-0 results in `pre_agent_work` are the current
  reference.
