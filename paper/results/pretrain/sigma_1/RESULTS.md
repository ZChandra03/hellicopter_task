# Hazard-blind pre-training (direction 7), σ = 1

> **Superseded** by `../RESULTS.md`, which covers 10 seeds at σ = 1 and 2 with
> paired statistics. Kept as a record of the 5-seed pilot.

This document covers the following.
- **Scripts.** `train.py` (options `pre_task`, `pre_epochs`) and
  `scripts/analyze_pretrain.py`.
- **Outputs.** `RESULTS_auto.md`, `events.csv`, per-run CSVs,
  `pretrain_curves.png`, and `../../figures/fig11_pretrain_sigma_1.*`.
- **Runs.** Joint objective; seeds 0–4. Each run uses the same initial weights
  and data order as the baseline joint run of that seed.
- **Pilot run.** `gru/joint_pre-lowh10/seed_0` is a pilot and is not used.

## Design

Before the joint objective, each network is trained only on its report head,
for P = 5 or 15 epochs (240 steps each), on one of two hazard-blind tasks.

| pre-task | what the network reports | trials used | the strategy it gives |
|---|---|---|---|
| **last evidence** | sign(e_K) | all | the last-evidence heuristic; conflict accuracy 0.01–0.04, i.e. it copies the last sample |
| **stable world** | true final state | hazard < 0.2 only | perfect integration of all samples; retention ≈ +0.45 in both hazard quartiles, conflict accuracy 0.34–0.39 |

After pre-training, the optimiser is reset and the joint objective is trained
for 30 epochs, analysed like the main runs. Times below are in epochs after
the switch. Each Δ is paired against the baseline (same seed). With 5 seeds,
the smallest possible two-sided Wilcoxon p is 0.0625, so sign counts are given.

## Results

Median onset of gating (t_gate) after the switch:

| | baseline | last evidence, 5 ep | last evidence, 15 ep | stable world, 5 ep | stable world, 15 ep |
|---|---|---|---|---|---|
| GRU | 10.0 | 7.0 (Δ −3.0; 5/5 earlier) | 8.0 (Δ −2.5; 4/5 earlier) | 6.5 (Δ −4.5; 5/5 earlier) | 4.0 (Δ −7.0; 5/5 earlier) |
| LSTM | 6.5 | 7.0 (Δ +1.0; 3/5 later, 2 tied) | 21.0 (Δ +15.5; 5/5 later) | 4.0 (Δ −2.5; 5/5 earlier) | 2.5 (Δ −2.5; 5/5 earlier) |
| RNN | 11.5 | 25.0 in the 3/5 that gate (4/5 later) | never (0/5) | 6.5 (Δ −3.5; 4/5 earlier) | 10.0 (mixed, 2/5 earlier) |

- **Final networks.** Every network that gates reaches the same final
  retention as the baseline: q1 0.24–0.32, q4 −0.26 to −0.35. Pre-training
  changes when gating arrives, not what it becomes.
- **Stable-world pre-training.**
  - The pre-trained network already integrates, but in both hazard quartiles
    (q1 +0.42–0.49, q4 +0.20–0.24).
  - Hazard is already partly linearly decodable (R² 0.33–0.43), simply as a
    by-product of integrating evidence.
  - Within half an epoch of the switch, retention collapses in both quartiles
    (GRU seed 0: q1 0.42 → 0.08, q4 0.22 → 0.05).
  - Gating then develops faster than from scratch.
  - The integrator is not reused as it is, but its hazard signal gives the
    joint objective a head start.
- **Last-evidence pre-training.**
  - In the GRU it helps slightly.
  - In the LSTM, 15 epochs of it delay gating by 15 epochs (5/5).
  - In the vanilla RNN it can block learning outright. After 15 epochs, no
    RNN represents hazard (R² ≈ 0) or integrates within 30 epochs, and their
    retention stays at 0 in both quartiles.
  - The heuristic is a stable solution. The longer it is trained, the harder
    it is to leave.

## Summary

- **A hazard-blind stage is not an obstacle in itself.** Starting from a
  hazard-blind integrator speeds up gating in every architecture (GRU and
  LSTM 10/10 seeds; RNN with 5 epochs, 4/5).
- **Starting from the copy-the-last-sample heuristic is different.** It
  slows or prevents the transition in LSTMs and vanilla RNNs, and the effect
  grows with how long the heuristic was trained.
- **Fit with the main runs.**
  - In ordinary training at σ = 1, GRUs and LSTMs do sit on the last-evidence
    rule for a few epochs.
  - A short heuristic phase like that costs little: with 5 epochs of it,
    GRUs gate earlier and LSTMs only 1 epoch later.
  - Only a long one entrenches.
  - Integration, the stage-1 solution at higher noise and in vanilla RNNs,
    is a stepping stone.
  - The last-evidence rule is a solution that becomes harder to leave the
    longer it is trained.
