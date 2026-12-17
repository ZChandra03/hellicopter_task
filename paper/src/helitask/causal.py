"""Causal interventions on the state of a trained network.

Directions are ridge decoders fitted on states of *training* trials (all
timesteps; the Bayesian quantity after the most recent item is the target).
Interventions are applied after every update of an explicit step-by-step
rollout:

* ``clamp``: s <- s - P P^T (s - m_t). The component of the state in the
  orthonormal subspace P is fixed to its across-trial mean at that timestep,
  removing any trial-by-trial information carried there.
* ``set_hazard``: s <- s + u (h* - w.(s - mu) - b) / (w.u), u = w/|w|. The
  decoded hazard is overwritten with the value h* at every step, along the
  decoder direction.
"""

from __future__ import annotations

import numpy as np
import torch

from .data import evidence_step_indices
from .statespace import _retention_by_bin


@torch.no_grad()
def states_all(model, x: torch.Tensor, batch_size: int = 250) -> torch.Tensor:
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        out.append(model.run_states(xb) if model.arch == "lstm" else model(xb)[2])
    return torch.cat(out)


def per_step_targets(q: np.ndarray, T: int, n_null: int = 4) -> np.ndarray:
    """Per-item quantity (N, K) -> per-timestep (N, T): value after the latest item."""
    idx = np.minimum(np.arange(T) // (n_null + 1), q.shape[1] - 1)
    return q[:, idx]


def ridge(X: np.ndarray, y: np.ndarray, lam: float = 1e-2):
    mu = X.mean(0)
    Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + lam * len(X) * Xc.var(0).mean() * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))
    pred = Xc @ w + y.mean()
    r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return w, float(y.mean()), mu, float(r2)


def encoding_axes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Encoding directions: least-squares regression of the centred states on
    the centred targets, X ~ Y B (B: (q, D)). Returns B^T (D, q). Unlike ridge
    decoders, these point where the variables actually move the state."""
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    B = np.linalg.lstsq(Yc, Xc, rcond=None)[0]
    return B.T


def orthonormal(*ws) -> np.ndarray:
    Q, _ = np.linalg.qr(np.column_stack(ws))
    return Q


@torch.no_grad()
def rollout(model, x: torch.Tensor, intervene=None, batch_size: int = 250):
    """Step-by-step rollout with an optional intervention f(s, t) -> s after each
    update. Returns final report logit, hazard logit (N,) as numpy."""
    reps, hazs = [], []
    T = x.shape[1]
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        s = torch.zeros(len(xb), model.state_dim, device=x.device)
        for t in range(T):
            s = model.step(xb[:, t], s)
            if intervene is not None:
                s = intervene(s, t)
        h = model.readout_h(s)
        reps.append(model.rep_head(h).squeeze(-1))
        hazs.append(model.haz_head(h).squeeze(-1))
    return torch.cat(reps).double().cpu().numpy(), torch.cat(hazs).double().cpu().numpy()


def behaviour(z: np.ndarray, zh: np.ndarray, es) -> dict:
    b = es.bayes
    y = es.split.true_report
    yp = es.split.true_predict
    rep = np.where(z >= 0, 1, -1)
    conf = es.conflict  # trials on which the last evidence is misleading
    out = {"acc_report": float((rep == y).mean()), "acc_conflict": float((rep[conf] == y[conf]).mean()),
           "agree_bayes": float((rep == b["report"]).mean()),
           "agree_lastev": float((rep == np.sign(es.split.evidence[:, -1])).mean()),
           "acc_predict": float((np.where(zh >= 0, 1, -1) == yp).mean())}
    Lprev = np.clip(b["log_odds"][:, -2], -8, 8)
    out.update(_retention_by_bin(z, Lprev, b["llr"][:, -1], b["hazard_mean"][:, -2], 4, "net"))
    out.update({k.replace("net_retain_rel_q1", "retain_all"): v
                for k, v in _retention_by_bin(z, Lprev, b["llr"][:, -1], b["hazard_mean"][:, -2], 1, "net").items()
                if k.endswith("q1")})
    return out


def make_clamp(P: np.ndarray, m_t: np.ndarray, dev):
    P = torch.tensor(P, dtype=torch.float32, device=dev)
    M = torch.tensor(m_t, dtype=torch.float32, device=dev)

    def f(s, t):
        return s - ((s - M[t]) @ P) @ P.T
    return f


def make_set_hazard(w: np.ndarray, b: float, mu: np.ndarray, h_star: float, dev, direction: np.ndarray | None = None):
    """Overwrite the decoded hazard with h_star by moving along ``direction``
    (default: the decoder direction itself)."""
    w_t = torch.tensor(w, dtype=torch.float32, device=dev)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)
    u = w_t if direction is None else torch.tensor(direction, dtype=torch.float32, device=dev)
    u = u / u.norm()
    wu = float(w_t @ u)

    def f(s, t):
        dec = (s - mu_t) @ w_t + b
        return s + (h_star - dec)[:, None] * u[None] / wu
    return f


__all__ = ["states_all", "per_step_targets", "ridge", "orthonormal", "rollout", "behaviour",
           "make_clamp", "make_set_hazard", "evidence_step_indices"]
