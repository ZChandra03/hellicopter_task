# paper/ — clean pipeline for the preprint

Question: how do recurrent networks (vanilla RNN, GRU, LSTM) trained on the
helicopter change-point task move from a last-evidence heuristic to
Bayesian-like inference, and what does that look like in low-dimensional state
space? Earlier exploratory work lives in `../pre_agent_work/` (phases 1–5) and
`../models/`; it is treated as prior work / hypotheses.

All commands are run from this folder with the repo venv:
`..\.venv\Scripts\python.exe scripts\<script>.py ...`

## Layout

| path | contents |
|---|---|
| `src/helitask/data.py` | load the pre-generated CSVs in `../variants/variants_current/sigma_k` (train 20×300, val 5×300, test 20×300 trials), cache to `data_cache/`, encode inputs (`[e_k, 1]` + 4 null `[0, 0]` steps between items → 96 steps) |
| `src/helitask/observers.py` | vectorised Bayesian ideal observer (matches `utils/NormativeModel.py` exactly), last-evidence report heuristic, sign-change hazard heuristic |
| `src/helitask/models.py` | `TwoHeadRNN(arch in {rnn, gru, lstm})`: one recurrent layer (128 units), bias-free report head (every step, trained on last) and hazard head (last step). `step()` gives an explicit single update (= cuDNN to 1e-7) for fixed-point / Jacobian work; LSTM full state is `[h, c]` |
| `src/helitask/objectives.py` | `joint` (true report + hazard), `report`, `hazard`, `lastev_joint` (report target = sign of last evidence, + hazard) |
| `src/helitask/evaluation.py` | behavioural metrics vs true targets and baselines (conflict / ambiguous trials, Bayes agreement, correlations), hidden states at evidence steps, participation ratio |
| `src/helitask/train.py` | config-driven training with fine-grained checkpoints and per-checkpoint validation metrics |
| `configs/base.json`, `configs/sweep_main.json` | hyper-parameters and the main sweep grid |
| `scripts/selftest.py` | observer vs original + stored accuracy tables; `step` vs cuDNN |
| `scripts/train_one.py` | train one network |
| `scripts/run_sweep.py` | resumable parallel sweep (skips runs with `done.json`) |
| `scripts/sweep_status.py` | sweep progress |
| `scripts/sanity_check.py` | per-checkpoint PR / predict / conflict accuracy for a new run or a legacy `models_n5` run |
| `results/runs/sigma_k/<arch>/<objective>/seed_s/` | training outputs (git-ignored) |
| `results/sanity/` | sanity-check tables |

## Training details

Matches `models/models_n5/train_nets.py`: Adam lr 3e-4, batch 25, grad-norm
clip 1.0, BCE (mean over active heads), 240 steps/epoch (20 CSVs × 12 batches;
batches never mix CSVs). Differences: **30 epochs instead of 10** (the prior
seed-2 run only transitioned at epoch 9–10 and report conflict accuracy keeps
improving after epoch 10; constant LR means the first 10 epochs are what a
10-epoch run would give), data pre-loaded on the GPU (≈15–40 s per run on a
GTX 1070), and a different (but seeded) shuffling RNG, so batch order is not
bit-identical to prior runs.

Seeding: `torch.manual_seed(seed)` before construction, so for each
(arch, seed) all four objectives share initial weights and batch order.

Checkpoints: step 0, 30 log-spaced steps, 10 per epoch for epochs 0–15, then
2 per epoch, and the final step (208 checkpoints/run, ≈15–55 MB/run).
`manifest.csv` has one row per checkpoint: step, epoch, file, mean train loss
since the previous checkpoint, validation BCEs (true report, last-evidence
report, hazard) and behavioural metrics.

## Sweep

```
..\.venv\Scripts\python.exe scripts\run_sweep.py --config configs\sweep_main.json --workers 3
..\.venv\Scripts\python.exe scripts\sweep_status.py
```

Log: `results/sweep_logs/sweep.log`; per-run logs in `results/sweep_logs/runs/`.
