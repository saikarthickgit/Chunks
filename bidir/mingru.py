"""Parallel-scan RNN baseline: bidirectional minGRU (Feng et al., 2024, "Were RNNs All We Needed?").

h_t = (1 - z_t) h_{t-1} + z_t g(h~_t), with z_t and h~_t depending on x_t only, so the whole
sequence is computed with a log-space scan (cumsum + logcumsumexp): no step-by-step loop.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def log_g(x):
    return torch.where(x >= 0, (Fn.relu(x) + 0.5).log(), -Fn.softplus(-x))


def reverse_within(x, n):
    """Reverse each row's first n[b] positions (padding stays at the end); self-inverse."""
    T = x.size(1)
    k = torch.arange(T, device=x.device).unsqueeze(0)
    idx = torch.where(k < n.unsqueeze(1), n.unsqueeze(1) - 1 - k, k)
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class MinGRU(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.proj = nn.Linear(d_in, 2 * hidden)

    def forward(self, x):
        k, h_tilde = self.proj(x).chunk(2, -1)
        log_coeffs = -Fn.softplus(k)                     # log(1 - z)
        log_values = -Fn.softplus(-k) + log_g(h_tilde)   # log(z * g(h~))
        a_star = log_coeffs.cumsum(1)
        return (a_star + torch.logcumsumexp(log_values - a_star, 1)).exp()


class MinGRUEncoder(nn.Module):
    """Embeddings -> 2*hidden, then `layers` bidirectional minGRU layers (pre-norm, residual)."""

    def __init__(self, n_words, n_upos, pdim, layers=1, hidden=128):
        super().__init__()
        self.wemb = nn.Embedding(n_words, 100, padding_idx=0)
        self.pemb = nn.Embedding(n_upos, pdim, padding_idx=0) if pdim else None
        d = 2 * hidden
        self.inp = nn.Linear(100 + pdim, d)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.fw = nn.ModuleList(MinGRU(d, hidden) for _ in range(layers))
        self.bw = nn.ModuleList(MinGRU(d, hidden) for _ in range(layers))
        self.dim, self.note_dim = d, 0

    def forward(self, b):
        x = self.wemb(b["W"])
        if self.pemb is not None:
            x = torch.cat([x, self.pemb(b["P"])], -1)
        x, n = self.inp(x), b["n"]
        for norm, fw, bw in zip(self.norms, self.fw, self.bw):
            y = norm(x)
            x = x + torch.cat([fw(y), reverse_within(bw(reverse_within(y, n)), n)], -1)
        return x, None
