"""Recurrent networks with a shared two-head interface.

All architectures: one recurrent layer (``nn.RNN`` tanh / ``nn.GRU`` /
``nn.LSTM``, batch_first), hidden size ``n_rnn``, and two bias-free linear
readouts as in the prior work (``models/models_n5/rnn_models.py``):

* report head: applied at every timestep, trained on the last one;
* hazard head: applied to the final hidden state.

``forward`` uses cuDNN. ``step`` is an explicit single-timestep update with the
same weights (checked against ``forward`` in ``scripts/selftest.py``); it is
what fixed-point / linearisation analyses should differentiate.

The *full* dynamical state is ``h`` for RNN/GRU and ``[h, c]`` for LSTM;
readouts only see ``h``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

ARCHS = ("rnn", "gru", "lstm")


class TwoHeadRNN(nn.Module):
    def __init__(self, arch: str = "gru", n_input: int = 2, n_rnn: int = 128):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}")
        self.arch, self.n_input, self.n_rnn = arch, n_input, n_rnn
        cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[arch]
        kw = {"nonlinearity": "tanh"} if arch == "rnn" else {}
        self.rnn = cls(input_size=n_input, hidden_size=n_rnn, num_layers=1, batch_first=True, **kw)
        self.rep_head = nn.Linear(n_rnn, 1, bias=False)
        self.haz_head = nn.Linear(n_rnn, 1, bias=False)

    # ------------------------------------------------------------------ cuDNN
    @property
    def state_dim(self) -> int:
        return 2 * self.n_rnn if self.arch == "lstm" else self.n_rnn

    def forward(self, x: torch.Tensor, state0: torch.Tensor | None = None):
        """x: (B, T, n_input) -> rep_logits (B, T), haz_logit (B,), h (B, T, n_rnn).

        ``state0``: optional (B, state_dim) initial full state.
        """
        hx = None
        if state0 is not None:
            if self.arch == "lstm":
                h0, c0 = state0.split(self.n_rnn, dim=-1)
                hx = (h0.unsqueeze(0).contiguous(), c0.unsqueeze(0).contiguous())
            else:
                hx = state0.unsqueeze(0).contiguous()
        h, _ = self.rnn(x, hx)
        rep = self.rep_head(h).squeeze(-1)
        haz = self.haz_head(h[:, -1]).squeeze(-1)
        return rep, haz, h

    # ------------------------------------------------------------ explicit step
    def step(self, x_t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """One update of the full state. x_t: (B, n_input), s: (B, state_dim)."""
        W_ih, W_hh = self.rnn.weight_ih_l0, self.rnn.weight_hh_l0
        b_ih, b_hh = self.rnn.bias_ih_l0, self.rnn.bias_hh_l0
        n = self.n_rnn
        if self.arch == "rnn":
            return torch.tanh(x_t @ W_ih.T + b_ih + s @ W_hh.T + b_hh)
        if self.arch == "gru":
            gi = x_t @ W_ih.T + b_ih
            gh = s @ W_hh.T + b_hh
            r = torch.sigmoid(gi[:, :n] + gh[:, :n])
            z = torch.sigmoid(gi[:, n:2 * n] + gh[:, n:2 * n])
            c = torch.tanh(gi[:, 2 * n:] + r * gh[:, 2 * n:])
            return (1 - z) * c + z * s
        h, c = s[:, :n], s[:, n:]
        g = x_t @ W_ih.T + b_ih + h @ W_hh.T + b_hh
        i, f, gg, o = g.split(n, dim=-1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
        h_new = torch.sigmoid(o) * torch.tanh(c_new)
        return torch.cat([h_new, c_new], dim=-1)

    def readout_h(self, s: torch.Tensor) -> torch.Tensor:
        """Visible hidden state ``h`` from a full state."""
        return s[..., : self.n_rnn]

    def run_states(self, x: torch.Tensor, state0: torch.Tensor | None = None) -> torch.Tensor:
        """Full-state trajectory (B, T, state_dim) via explicit steps."""
        b, t, _ = x.shape
        s = torch.zeros(b, self.state_dim, device=x.device) if state0 is None else state0
        out = []
        for k in range(t):
            s = self.step(x[:, k], s)
            out.append(s)
        return torch.stack(out, dim=1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
