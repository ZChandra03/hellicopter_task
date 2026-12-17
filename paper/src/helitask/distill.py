"""Minimal-circuit fits: distil a trained network into a k-unit student RNN.

The student (a GRU with k units and the same two-head interface) is trained to
reproduce the teacher's report logits and hazard-head readouts at every
evidence step (dense targets; with the final hazard logit alone the students
hit the same long plateau as the networks themselves) (MSE on logits clipped to +-10), on the training trials. Its
fidelity on held-out (validation) trials as a function of k gives the size of
the smallest recurrent circuit that implements the teacher's input-output
computation, a functional dimensionality that does not depend on PCA.
"""

from __future__ import annotations

import numpy as np
import torch

from .data import evidence_step_indices
from .models import TwoHeadRNN


@torch.no_grad()
def teacher_targets(model, x: torch.Tensor, ev_idx: np.ndarray, batch_size: int = 250):
    model.eval()
    reps, hazs = [], []
    idx = torch.as_tensor(ev_idx, device=x.device)
    for i in range(0, len(x), batch_size):
        r, _, hh = model(x[i:i + batch_size])
        reps.append(r.index_select(1, idx))
        hazs.append(model.haz_head(hh.index_select(1, idx)).squeeze(-1))  # hazard readout at every item
    return torch.cat(reps).clamp(-10, 10), torch.cat(hazs).clamp(-10, 10)


def fit_student(x_tr, rep_tr, haz_tr, x_va, rep_va, haz_va, k: int, ev_idx, arch: str = "gru",
                steps: int = 3000, lr: float = 3e-3, batch: int = 250, seed: int = 0,
                haz_weight: float = 1.0) -> dict:
    dev = x_tr.device
    torch.manual_seed(seed)
    st = TwoHeadRNN(arch, x_tr.shape[-1], k).to(dev)
    opt = torch.optim.Adam(st.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    idx = torch.as_tensor(ev_idx, device=dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(x_tr)
    for _ in range(steps):
        b = torch.randint(0, n, (batch,), generator=g).to(dev)
        r, _, hh = st(x_tr[b])
        h = st.haz_head(hh.index_select(1, idx)).squeeze(-1)
        loss = ((r.index_select(1, idx) - rep_tr[b]) ** 2).mean() + haz_weight * ((h - haz_tr[b]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(st.parameters(), 1.0)
        opt.step()
        sched.step()
    st.eval()
    with torch.no_grad():
        outs = [st(x_va[i:i + 250]) for i in range(0, len(x_va), 250)]
        r = torch.cat([o[0] for o in outs]).index_select(1, idx)
        h = torch.cat([o[1] for o in outs])
    rf, rvf = r[:, -1], rep_va[:, -1]
    haz_va = haz_va[:, -1]

    def r2(a, b):
        return float(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())

    return {
        "k": k,
        "rep_agree": float(((rf >= 0) == (rvf >= 0)).float().mean()),
        "haz_agree": float(((h >= 0) == (haz_va >= 0)).float().mean()),
        "rep_r2_final": r2(rf, rvf),
        "rep_r2_all": r2(r.flatten(), rep_va.flatten()),
        "haz_r2": r2(h, haz_va),
    }


# --------------------------------------------------------------------------
# Latent-circuit fit (state-supervised).
#
# Output-only distillation (fit_student) fails at the Bayesian stage: students
# of any size (k = 1..8) stay on the heuristic plateau and never pick up the
# hazard computation within 3000 steps, mirroring the networks' own long
# plateau. Supervising the student's latent state densely solves this.
#
# Model: y_t = GRU_k(y_{t-1}, x_t) (k units, zero initial state), embedded as
# s_hat_t = mu + P_k (W y_t + c), where P_k are the teacher's top-k PCs. The
# loss is the squared error to the teacher's PC coordinates at every timestep.
# Fidelity is measured on validation trials by (i) R^2 of the PC coordinates
# and (ii) agreement of the teacher's own report / hazard readouts applied to
# the reconstructed state with the teacher's real outputs.
# --------------------------------------------------------------------------
def latent_circuit_fit(S_tr: torch.Tensor, S_va: torch.Tensor, x_tr: torch.Tensor, x_va: torch.Tensor,
                       mu: torch.Tensor, V: torch.Tensor, teacher, k: int, steps: int = 4000,
                       lr: float = 3e-3, batch: int = 250, seed: int = 0) -> dict:
    """S_*: teacher full states (N, T, D) on the GPU; mu (D,), V (D, >=k) PCA of S_tr."""
    dev = x_tr.device
    P = V[:, :k]
    Ytr = (S_tr - mu) @ P
    scale = Ytr.pow(2).mean()
    torch.manual_seed(seed)
    st = TwoHeadRNN("gru", x_tr.shape[-1], k).to(dev)
    emb = torch.nn.Linear(k, k).to(dev)
    params = list(st.rnn.parameters()) + list(emb.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(x_tr), (batch,), generator=g).to(dev)
        _, _, hs = st(x_tr[b])
        loss = ((emb(hs) - Ytr[b]) ** 2).mean() / scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        yh = torch.cat([emb(st(x_va[i:i + 250])[2]) for i in range(0, len(x_va), 250)])
        Yva = (S_va - mu) @ P
        r2 = 1 - ((yh - Yva) ** 2).sum() / ((Yva - Yva.mean((0, 1))) ** 2).sum()
        s_hat = mu + yh[:, -1] @ P.T
        h_hat = teacher.readout_h(s_hat)
        h_true = teacher.readout_h(S_va[:, -1])
        r_hat, r_true = teacher.rep_head(h_hat).squeeze(-1), teacher.rep_head(h_true).squeeze(-1)
        z_hat, z_true = teacher.haz_head(h_hat).squeeze(-1), teacher.haz_head(h_true).squeeze(-1)
        # upper bound: the teacher's outputs from its own state projected on the k PCs
        s_proj = mu + ((S_va[:, -1] - mu) @ P) @ P.T
        h_proj = teacher.readout_h(s_proj)
        r_proj, z_proj = teacher.rep_head(h_proj).squeeze(-1), teacher.haz_head(h_proj).squeeze(-1)
    agree = lambda a, b: float(((a >= 0) == (b >= 0)).float().mean())  # noqa: E731
    return {"k": k, "lc_pc_r2": float(r2), "lc_rep_agree": agree(r_hat, r_true), "lc_haz_agree": agree(z_hat, z_true),
            "proj_rep_agree": agree(r_proj, r_true), "proj_haz_agree": agree(z_proj, z_true)}


def embedded_circuit_fit(S_tr: torch.Tensor, S_va: torch.Tensor, x_tr: torch.Tensor, x_va: torch.Tensor,
                         mu: torch.Tensor, V: torch.Tensor, teacher, k: int, ev_idx, steps: int = 4000,
                         lr: float = 3e-3, batch: int = 250, seed: int = 0, out_weight: float = 1.0) -> dict:
    """Latent circuit with a *learned* orthonormal embedding Q (D x k), in the
    spirit of Langdon & Engel's latent-circuit model.

    A k-unit GRU produces z_t; the teacher state is reconstructed as
    s_hat = mu + z_t Q^T. Loss = fraction of teacher state variance left
    unexplained + out_weight * MSE between the teacher's own report/hazard
    readouts of s_hat and of s, at every evidence step. Unlike
    ``latent_circuit_fit`` (fixed top-k PCs), Q can pick up low-variance but
    output-relevant directions. Q is initialised from the top-k PCs.
    """
    dev = x_tr.device
    idx = torch.as_tensor(ev_idx, device=dev)
    var_tot = (S_tr - mu).pow(2).sum(-1).mean()

    def outputs(s):
        h = teacher.readout_h(s)
        return teacher.rep_head(h).squeeze(-1).clamp(-10, 10), teacher.haz_head(h).squeeze(-1).clamp(-10, 10)

    with torch.no_grad():
        Rtr, Htr = zip(*[outputs(S_tr[i:i + 250].index_select(1, idx)) for i in range(0, len(S_tr), 250)])
        Rtr, Htr = torch.cat(Rtr), torch.cat(Htr)
    torch.manual_seed(seed)
    st = TwoHeadRNN("gru", x_tr.shape[-1], k).to(dev)
    emb = torch.nn.Linear(k, k).to(dev)
    A = torch.nn.Parameter(V[:, :k].clone())
    params = list(st.rnn.parameters()) + list(emb.parameters()) + [A]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        Q, _ = torch.linalg.qr(A)
        b = torch.randint(0, len(x_tr), (batch,), generator=g).to(dev)
        _, _, hs = st(x_tr[b])
        s_hat = mu + emb(hs) @ Q.T
        rec = (s_hat - S_tr[b]).pow(2).sum(-1).mean() / var_tot
        r, z = outputs(s_hat.index_select(1, idx))
        loss = rec + out_weight * (((r - Rtr[b]) ** 2).mean() + ((z - Htr[b]) ** 2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    with torch.no_grad():
        Q, _ = torch.linalg.qr(A)
        yh = torch.cat([emb(st(x_va[i:i + 250])[2]) for i in range(0, len(x_va), 250)])
        Yva = (S_va - mu) @ Q
        r2 = 1 - ((yh - Yva) ** 2).sum() / ((Yva - Yva.mean((0, 1))) ** 2).sum()
        var_cap = float(Yva.pow(2).sum(-1).mean() / (S_va - mu).pow(2).sum(-1).mean())
        r_hat, z_hat = outputs(mu + yh[:, -1] @ Q.T)
        r_true, z_true = outputs(S_va[:, -1])
        r_proj, z_proj = outputs(mu + Yva[:, -1] @ Q.T)
        ang = torch.linalg.svdvals(Q.T @ V[:, :k]).clamp(max=1)
    agree = lambda a, b: float(((a >= 0) == (b >= 0)).float().mean())  # noqa: E731
    return {"k": k, "ec_q_r2": float(r2), "ec_rep_agree": agree(r_hat, r_true), "ec_haz_agree": agree(z_hat, z_true),
            "ec_proj_rep_agree": agree(r_proj, r_true), "ec_proj_haz_agree": agree(z_proj, z_true),
            "ec_var_captured": var_cap, "ec_mean_cos_to_pcs": float(ang.mean())}
