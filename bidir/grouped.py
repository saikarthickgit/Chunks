"""Run several LSTMs with DIFFERENT weights at the same time (one batched matmul per step).

split + seam: forward reader over words 1..n/2 and backward reader over n..n/2+1, in lockstep.
fwd2 + seam:  forward reader from word 1 and a second forward reader from the middle, in lockstep.
Both have a critical path of n/2 steps while keeping separate weights. The full BiLSTM gets the
same treatment (its two directions in lockstep, critical path n) so the comparison is fair.

    python -m bidir.grouped          # equivalence check + latency table -> results/grouped.json
"""
import json
import time

import torch
import torch.nn as nn

from .data import ROOT

OUT = ROOT / "results" / "grouped.json"
E, H = 132, 128


class GroupedLSTM(nn.Module):
    """G independent single-layer LSTMs (PyTorch gate order i, f, g, o) advanced together."""

    def __init__(self, lstms):
        super().__init__()
        self.w_ih = nn.Parameter(torch.stack([m.weight_ih_l0.t() for m in lstms]))  # G,E,4H
        self.w_hh = nn.Parameter(torch.stack([m.weight_hh_l0.t() for m in lstms]))  # G,H,4H
        self.b = nn.Parameter(torch.stack([m.bias_ih_l0 + m.bias_hh_l0 for m in lstms]))
        self.H = lstms[0].hidden_size

    def forward(self, x):
        """x (G, B, L, E), each group already in its own reading order -> (G, B, L, H)."""
        G, B, L, _ = x.shape
        xw = torch.matmul(x, self.w_ih.unsqueeze(1)) + self.b[:, None, None]  # all steps at once
        h = x.new_zeros(G, B, self.H)
        c = x.new_zeros(G, B, self.H)
        out = []
        for t in range(L):
            g = xw[:, :, t] + torch.bmm(h, self.w_hh)
            i, f, gg, o = g.chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
            h = torch.sigmoid(o) * torch.tanh(c)
            out.append(h)
        return torch.stack(out, 2)


class Readers(nn.Module):
    def __init__(self):
        super().__init__()
        self.f, self.b, self.f2 = (nn.LSTM(E, H, batch_first=True) for _ in range(3))
        self.g_split = GroupedLSTM([self.f, self.b])
        self.g_fwd2 = GroupedLSTM([self.f, self.f2])
        self.g_full = GroupedLSTM([self.f, self.b])

    # --- cuDNN, one reader after the other (current implementation)
    def fwd(self, x):
        return self.f(x)[0]

    def full_seq(self, x):
        return torch.cat([self.f(x)[0], self.b(x.flip(1))[0].flip(1)], -1)

    def split_seq(self, x):
        s = x.size(1) // 2
        return torch.cat([self.f(x[:, :s])[0], self.b(x[:, s:].flip(1))[0].flip(1)], 1)

    def fwd2_seq(self, x):
        s = x.size(1) // 2
        return torch.cat([self.f(x[:, :s])[0], self.f2(x[:, s:])[0]], 1)

    # --- cuDNN, the two readers on two CUDA streams (overlap only once captured in a graph)
    def _two_streams(self, run_a, run_b):
        if not hasattr(self, "_st"):
            self._st = (torch.cuda.Stream(), torch.cuda.Stream())
        cur = torch.cuda.current_stream()
        for s in self._st:
            s.wait_stream(cur)
        with torch.cuda.stream(self._st[0]):
            a = run_a()
        with torch.cuda.stream(self._st[1]):
            b = run_b()
        for s in self._st:
            cur.wait_stream(s)
        return a, b

    def full_streams(self, x):
        a, b = self._two_streams(lambda: self.f(x)[0], lambda: self.b(x.flip(1))[0].flip(1))
        return torch.cat([a, b], -1)

    def split_streams(self, x):
        s = x.size(1) // 2
        a, b = self._two_streams(lambda: self.f(x[:, :s])[0],
                                 lambda: self.b(x[:, s:].flip(1))[0].flip(1))
        return torch.cat([a, b], 1)

    def fwd2_streams(self, x):
        s = x.size(1) // 2
        a, b = self._two_streams(lambda: self.f(x[:, :s])[0], lambda: self.f2(x[:, s:])[0])
        return torch.cat([a, b], 1)

    # --- fused Triton kernel: each reader on its own SM, all steps inside one kernel
    def _tri(self, key, lstms, prec):
        from .triton_lstm import TritonGroupedLSTM
        if not hasattr(self, "_tk"):
            self._tk = {}
        if (key, prec) not in self._tk:
            self._tk[key, prec] = TritonGroupedLSTM(lstms, prec).to(self.f.weight_hh_l0.device)
        return self._tk[key, prec]

    def fwd_triton(self, x, prec="ieee"):
        return self._tri("fwd", [self.f], prec)(x[None])[0]

    def full_triton(self, x, prec="ieee"):
        o = self._tri("full", [self.f, self.b], prec)(torch.stack([x, x.flip(1)]))
        return torch.cat([o[0], o[1].flip(1)], -1)

    def split_triton(self, x, prec="ieee"):
        s = x.size(1) // 2
        o = self._tri("split", [self.f, self.b], prec)(torch.stack([x[:, :s], x[:, s:].flip(1)]))
        return torch.cat([o[0], o[1].flip(1)], 1)

    def fwd2_triton(self, x, prec="ieee"):
        s = x.size(1) // 2
        o = self._tri("fwd2", [self.f, self.f2], prec)(torch.stack([x[:, :s], x[:, s:]]))
        return torch.cat([o[0], o[1]], 1)

    def _pers(self, key, lstms):
        from .triton_lstm import TritonPersistentLSTM
        if not hasattr(self, "_pk"):
            self._pk = {}
        if key not in self._pk:
            self._pk[key] = TritonPersistentLSTM(lstms, "tf32").to(self.f.weight_hh_l0.device)
        return self._pk[key]

    def fwd_pers(self, x):
        return self._pers("fwd", [self.f])(x[None])[0]

    def full_pers(self, x):
        o = self._pers("full", [self.f, self.b])(torch.stack([x, x.flip(1)]))
        return torch.cat([o[0], o[1].flip(1)], -1)

    def split_pers(self, x):
        s = x.size(1) // 2
        o = self._pers("split", [self.f, self.b])(torch.stack([x[:, :s], x[:, s:].flip(1)]))
        return torch.cat([o[0], o[1].flip(1)], 1)

    def fwd2_pers(self, x):
        s = x.size(1) // 2
        o = self._pers("fwd2", [self.f, self.f2])(torch.stack([x[:, :s], x[:, s:]]))
        return torch.cat([o[0], o[1]], 1)

    def fwd_triton_tf32(self, x):
        return self.fwd_triton(x, "tf32")

    def full_triton_tf32(self, x):
        return self.full_triton(x, "tf32")

    def split_triton_tf32(self, x):
        return self.split_triton(x, "tf32")

    def fwd2_triton_tf32(self, x):
        return self.fwd2_triton(x, "tf32")

    # --- grouped: both readers in lockstep, separate weights
    def full_grouped(self, x):
        o = self.g_full(torch.stack([x, x.flip(1)]))
        return torch.cat([o[0], o[1].flip(1)], -1)

    def split_grouped(self, x):
        s = x.size(1) // 2
        o = self.g_split(torch.stack([x[:, :s], x[:, s:].flip(1)]))
        return torch.cat([o[0], o[1].flip(1)], 1)

    def fwd2_grouped(self, x):
        s = x.size(1) // 2
        o = self.g_fwd2(torch.stack([x[:, :s], x[:, s:]]))
        return torch.cat([o[0], o[1]], 1)


VARIANTS = ["fwd", "full_seq", "full_streams", "full_grouped", "split_seq", "split_streams",
            "split_grouped", "fwd2_seq", "fwd2_streams", "fwd2_grouped"]
TRITON = ["fwd_triton", "full_triton", "split_triton", "fwd2_triton", "fwd_triton_tf32",
          "full_triton_tf32", "split_triton_tf32", "fwd2_triton_tf32"]
PERS = ["fwd_pers", "full_pers", "split_pers", "fwd2_pers"]
TRITON += PERS
VARIANTS += TRITON
CUDA_ONLY = {"full_streams", "split_streams", "fwd2_streams"} | set(TRITON)
LENGTHS = [16, 64, 256, 512, 1024]


def check_equivalence(m, dev):
    x = torch.randn(3, 40, E, device=dev)
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False  # cuDNN LSTMs default to TF32; compare in true fp32
    with torch.no_grad():
        pairs = [("full_seq", "full_grouped"), ("split_seq", "split_grouped"),
                 ("fwd2_seq", "fwd2_grouped")]
        if dev == "cuda":
            pairs += [("full_seq", "full_streams"), ("split_seq", "split_streams"),
                      ("fwd2_seq", "fwd2_streams"), ("fwd", "fwd_triton"),
                      ("full_seq", "full_triton"), ("split_seq", "split_triton"),
                      ("fwd2_seq", "fwd2_triton")]
            pairs_tf32 = [("fwd", "fwd_pers"), ("full_seq", "full_pers"),
                          ("split_seq", "split_pers"), ("fwd2_seq", "fwd2_pers")]
        for a, b in pairs:
            err = (getattr(m, a)(x) - getattr(m, b)(x)).abs().max().item()
            print(f"{dev}: {a} vs {b}: max abs diff {err:.2e}")
            assert err < 1e-5
        if dev == "cuda":  # TF32 kernels: compare against cuDNN in its default TF32 mode
            torch.backends.cudnn.allow_tf32 = True
            for a, b in pairs_tf32:
                err = (getattr(m, a)(x) - getattr(m, b)(x)).abs().max().item()
                print(f"{dev}: {a} vs {b} (tf32): max abs diff {err:.2e}")
                assert err < 5e-3
    torch.backends.cudnn.allow_tf32 = tf32


def timer(m, name, x, graph, reps):
    fn = getattr(m, name)
    if x.is_cuda and graph:
        static = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn(static)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn(static)
        run = g.replay
    else:
        run = lambda: fn(x)
        for _ in range(3):
            run()
    sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        run()
        sync()
        ts.append(time.perf_counter() - t0)
    return 1e3 * min(ts)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rows = []
    for dev in ("cuda", "cpu"):
        m = Readers().to(dev).eval()
        check_equivalence(m, dev)
        for batch in (1, 64):
            for n in LENGTHS:
                if dev == "cpu" and batch * n > 64 * 256:
                    continue
                x = torch.randn(batch, n, E, device=dev)
                for graph in ((False, True) if dev == "cuda" else (False,)):
                    for v in VARIANTS:
                        if dev == "cpu" and v in CUDA_ONLY:
                            continue
                        rows.append(dict(device=dev, batch=batch, n=n, graph=graph, variant=v,
                                         ms=timer(m, v, x, graph, 20 if dev == "cuda" else 5)))
                    print(dev, batch, n, "graph" if graph else "eager",
                          {r["variant"]: round(r["ms"], 2) for r in rows
                           if (r["device"], r["batch"], r["n"], r["graph"]) ==
                           (dev, batch, n, graph)},
                          flush=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
