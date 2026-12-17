"""Training objectives.

Each objective names which heads are trained and against which report target.
The loss is the mean of the active heads' binary cross-entropies (as in the
prior ``bce`` runs). Targets are coded 0/1.

* ``joint``        report <- true final state, hazard <- (h >= 0.5)
* ``report``       report <- true final state only
* ``hazard``       hazard <- (h >= 0.5) only
* ``lastev_joint`` report <- sign(last evidence) (heuristic target), plus hazard
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

OBJECTIVES = {
    #  name           (report target or None, train hazard?)
    "joint": ("true", True),
    "report": ("true", False),
    "hazard": (None, True),
    "lastev_joint": ("lastev", True),
}


def report_target(objective: str, true_report01: torch.Tensor, lastev01: torch.Tensor):
    kind = OBJECTIVES[objective][0]
    if kind is None:
        return None
    return true_report01 if kind == "true" else lastev01


def objective_loss(objective: str, rep_last: torch.Tensor, haz: torch.Tensor,
                   y_rep_true: torch.Tensor, y_rep_lastev: torch.Tensor,
                   y_haz: torch.Tensor) -> torch.Tensor:
    rep_kind, use_haz = OBJECTIVES[objective]
    losses = []
    if rep_kind is not None:
        y = y_rep_true if rep_kind == "true" else y_rep_lastev
        losses.append(F.binary_cross_entropy_with_logits(rep_last, y))
    if use_haz:
        losses.append(F.binary_cross_entropy_with_logits(haz, y_haz))
    return sum(losses) / len(losses)
