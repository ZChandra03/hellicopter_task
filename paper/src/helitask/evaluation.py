"""Behavioural evaluation of a network against the true targets and baselines."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import TaskSplit, encode_inputs, evidence_step_indices
from .observers import bayes_observer, last_evidence_report


class EvalSet:
    """A split prepared for fast repeated evaluation on one device."""

    def __init__(self, split: TaskSplit, device, n_null: int = 4):
        self.split = split
        self.n_null = n_null
        self.x = encode_inputs(split.evidence, n_null).to(device)
        self.y_rep = torch.as_tensor((split.true_report + 1) / 2, dtype=torch.float32, device=device)
        self.lastev = last_evidence_report(split.evidence)
        self.y_lastev = torch.as_tensor((self.lastev + 1) / 2, dtype=torch.float32, device=device)
        self.y_haz = torch.as_tensor((split.true_predict + 1) / 2, dtype=torch.float32, device=device)
        self.bayes = bayes_observer(split.evidence, split.sigma)
        self.conflict = self.lastev != split.true_report          # last evidence is misleading
        self.ambiguous = np.abs(split.evidence[:, -1]) <= 0.2
        self.bayes_vs_lastev = self.bayes["report"] != self.lastev  # Bayes overrides last evidence
        self.ev_idx = evidence_step_indices(split.evidence.shape[1], n_null)


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def evaluate(model, es: EvalSet, batch_size: int = 2000) -> dict[str, float]:
    was_training = model.training
    model.eval()
    reps, hazs = [], []
    for i in range(0, len(es.x), batch_size):
        r, h, _ = model(es.x[i:i + batch_size])
        reps.append(r[:, -1])
        hazs.append(h)
    rep, haz = torch.cat(reps), torch.cat(hazs)
    if was_training:
        model.train()
    out = {
        "val_bce_rep_true": F.binary_cross_entropy_with_logits(rep, es.y_rep).item(),
        "val_bce_rep_lastev": F.binary_cross_entropy_with_logits(rep, es.y_lastev).item(),
        "val_bce_haz": F.binary_cross_entropy_with_logits(haz, es.y_haz).item(),
    }
    rep_np, haz_np = rep.cpu().numpy(), haz.cpu().numpy()
    r = np.where(rep_np >= 0, 1, -1)
    p = np.where(haz_np >= 0, 1, -1)
    s = es.split
    b = es.bayes
    out.update({
        "acc_report": float(np.mean(r == s.true_report)),
        "acc_predict": float(np.mean(p == s.true_predict)),
        "agree_lastev": float(np.mean(r == es.lastev)),
        "agree_bayes_report": float(np.mean(r == b["report"])),
        "agree_bayes_predict": float(np.mean(p == b["predict"])),
        "acc_report_conflict": float(np.mean(r[es.conflict] == s.true_report[es.conflict])),
        "acc_report_ambiguous": float(np.mean(r[es.ambiguous] == s.true_report[es.ambiguous])),
        # trials where the Bayesian observer disagrees with last evidence:
        # fraction where the network sides with Bayes
        "bayes_override_rate": float(np.mean(r[es.bayes_vs_lastev] == b["report"][es.bayes_vs_lastev])),
        "corr_rep_bayes_logodds": _corr(rep_np, b["log_odds"][:, -1]),
        "corr_haz_bayes_hmean": _corr(haz_np, b["hazard_mean"][:, -1]),
        "corr_haz_true_hazard": _corr(haz_np, s.true_hazard),
    })
    return out


def baseline_metrics(es: EvalSet) -> dict[str, float]:
    s, b = es.split, es.bayes
    return {
        "bayes_acc_report": float(np.mean(b["report"] == s.true_report)),
        "bayes_acc_predict": float(np.mean(b["predict"] == s.true_predict)),
        "lastev_acc_report": float(np.mean(es.lastev == s.true_report)),
        "bayes_acc_report_conflict": float(np.mean(b["report"][es.conflict] == s.true_report[es.conflict])),
        "n_conflict": int(es.conflict.sum()),
        "n_bayes_vs_lastev": int(es.bayes_vs_lastev.sum()),
    }


@torch.no_grad()
def hidden_at_evidence(model, es: EvalSet, full_state: bool = False, batch_size: int = 2000) -> np.ndarray:
    """Hidden states right after each evidence item: (N, K, n). ``full_state``
    returns [h, c] for LSTM (slower explicit stepping)."""
    model.eval()
    idx = torch.as_tensor(es.ev_idx, device=es.x.device)
    outs = []
    for i in range(0, len(es.x), batch_size):
        xb = es.x[i:i + batch_size]
        if full_state and model.arch == "lstm":
            h = model.run_states(xb)
        else:
            h = model(xb)[2]
        outs.append(h.index_select(1, idx).cpu().numpy())
    return np.concatenate(outs)


def participation_ratio(states: np.ndarray) -> float:
    z = states.reshape(-1, states.shape[-1]).astype(np.float64)
    z = z - z.mean(0)
    ev = np.clip(np.linalg.eigvalsh(z.T @ z / max(len(z) - 1, 1)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if (ev ** 2).sum() > 0 else float("nan")
