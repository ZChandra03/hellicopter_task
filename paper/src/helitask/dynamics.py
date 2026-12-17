"""Local dynamics: slow modes of the autonomous (null-input) map and of one
evidence cycle, evaluated on empirical states.

For states sampled from real trajectories right after an evidence item, we
compute the Jacobian of

* the null map  s -> F(s, [0, 0])                    ("null")
* one zero-evidence cycle: four null updates and one update with the
  evidence-present input [0, 1] (evidence value 0)   ("cycle")

and count eigenvalues with modulus above thresholds. Near-unit eigenvalues are
directions along which information persists (slow modes / approximate
continuous attractors). A line-attractor heuristic should show ~1 slow mode;
a belief x hazard computation should show ~2.

Also returned: alignment of the slowest eigenvectors with the report readout
and with a hazard decoder.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.func import jacrev, vmap


def _maps(model, n_null: int = 4):
    D = model.state_dim
    dev = next(model.parameters()).device
    x0 = torch.zeros(1, 2, device=dev)
    xe = torch.tensor([[0.0, 1.0]], device=dev)

    def null(s):
        return model.step(x0, s[None])[0]

    def cycle(s):
        s = s[None]
        for _ in range(n_null):
            s = model.step(x0, s)
        return model.step(xe, s)[0]

    return null, cycle, D


def slow_modes(model, states: torch.Tensor, thresholds=(0.9, 0.95, 0.99), cycle_thresholds=(0.5, 0.7, 0.9),
               directions: dict | None = None):
    """states: (M, D) full states. ``directions``: name -> (D,) vectors (e.g. the
    report readout, a hazard decoder). Returns medians over states of the
    eigenvalue counts / moduli and of |cos| between the slowest (right)
    eigenvectors of each map and each direction."""
    null, cycle, D = _maps(model)
    Jn = vmap(jacrev(null))(states).detach()          # (M, D, D)
    Jc = vmap(jacrev(cycle))(states).detach()
    out = {}
    for name, J, thr in (("null", Jn, thresholds), ("cycle", Jc, cycle_thresholds)):
        ev = torch.linalg.eigvals(J.double()).abs().cpu().numpy()  # (M, D)
        ev = -np.sort(-ev, axis=1)
        for t in thr:
            out[f"{name}_n_above_{t}"] = float(np.median((ev > t).sum(1)))
        for i in range(3):
            out[f"{name}_lam{i + 1}"] = float(np.median(ev[:, i]))
        if directions:
            lam, vec = torch.linalg.eig(J.double())            # (M, D), (M, D, D)
            order = lam.abs().argsort(dim=1, descending=True)
            for i in range(2):
                v = torch.gather(vec, 2, order[:, i][:, None, None].expand(-1, vec.shape[1], 1))[..., 0]
                v = v.real / (v.real.norm(dim=1, keepdim=True) + 1e-12)
                for dn, d in directions.items():
                    d = torch.as_tensor(d, dtype=torch.float64, device=v.device)
                    d = d / d.norm()
                    out[f"{name}_v{i + 1}_cos_{dn}"] = float((v @ d).abs().median())
    return out
