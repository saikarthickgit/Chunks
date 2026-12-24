"""Where does split reading lose its speed? Encoder-only timing of sequential vs parallel runs.

All inputs are already-embedded batches of equal-length sentences (no packing), so only the
recurrent work is timed. Variants:
  fwd           one LSTM over n words                                   (n sequential steps)
  full_seq      forward LSTM, then backward LSTM, one after the other   (2n steps on one stream)
  full_cudnn    nn.LSTM(bidirectional=True): cuDNN runs both directions together
  split_seq     forward over 1..n/2, then backward over n/2+1..n        (current implementation)
  split_par     the two halves at the same time (CUDA streams / two CPU threads)
  split_shared  both halves through ONE LSTM call (halves stacked in the batch; shared weights)

    python -m bidir.parallel
"""
import json
import time

import torch
import torch.nn as nn

from .data import ROOT

OUT = ROOT / "results" / "parallel.json"
E, H = 132, 128  # input = word 100 + UPOS 32, hidden 128 per direction
LENGTHS = [16, 32, 64, 128, 256, 512, 1024]
BATCHES = [1, 64]


class Variants(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.LSTM(E, H, batch_first=True)
        self.b = nn.LSTM(E, H, batch_first=True)
        self.bi = nn.LSTM(E, H, batch_first=True, bidirectional=True)
        self.s1 = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.s2 = torch.cuda.Stream() if torch.cuda.is_available() else None

    def fwd(self, x):
        return self.f(x)[0]

    def full_seq(self, x):
        return torch.cat([self.f(x)[0], self.b(x.flip(1))[0].flip(1)], -1)

    def full_cudnn(self, x):
        return self.bi(x)[0]

    def split_seq(self, x):
        s = x.size(1) // 2
        return torch.cat([self.f(x[:, :s])[0], self.b(x[:, s:].flip(1))[0].flip(1)], 1)

    def split_par(self, x):
        s = x.size(1) // 2
        if x.is_cuda:
            cur = torch.cuda.current_stream()
            self.s1.wait_stream(cur), self.s2.wait_stream(cur)
            with torch.cuda.stream(self.s1):
                a = self.f(x[:, :s])[0]
            with torch.cuda.stream(self.s2):
                b = self.b(x[:, s:].flip(1))[0].flip(1)
            cur.wait_stream(self.s1), cur.wait_stream(self.s2)
            return torch.cat([a, b], 1)
        fut = torch.jit.fork(lambda t: self.b(t)[0], x[:, s:].flip(1))
        a = self.f(x[:, :s])[0]
        return torch.cat([a, torch.jit.wait(fut).flip(1)], 1)

    def split_shared(self, x):
        s, B = x.size(1) // 2, x.size(0)
        out = self.f(torch.cat([x[:, :s], x[:, s:].flip(1)], 0))[0]
        return torch.cat([out[:B], out[B:].flip(1)], 1)


VARIANTS = ["fwd", "full_seq", "full_cudnn", "split_seq", "split_par", "split_shared"]


@torch.no_grad()
def time_variant(m, name, x, reps):
    fn = getattr(m, name)
    sync = torch.cuda.synchronize if x.is_cuda else (lambda: None)
    for _ in range(3):
        fn(x)
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn(x)
        sync()
        ts.append(time.perf_counter() - t0)
    return 1e3 * min(ts)


def main():
    torch.set_num_interop_threads(2)  # lets the CPU split_par run its halves concurrently
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rows = []
    for dev in ("cuda", "cpu"):
        m = Variants().to(dev).eval()
        for B in BATCHES:
            for n in LENGTHS:
                if dev == "cpu" and B * n > 64 * 256:
                    continue
                x = torch.randn(B, n, E, device=dev)
                reps = 20 if dev == "cuda" else 5
                for v in VARIANTS:
                    rows.append(dict(device=dev, batch=B, n=n, variant=v,
                                     ms=time_variant(m, v, x, reps)))
                print(dev, B, n, {r["variant"]: round(r["ms"], 2) for r in rows[-6:]},
                      flush=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
