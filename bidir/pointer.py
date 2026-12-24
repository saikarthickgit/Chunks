"""Pointer chasing across chunks: does the best number of rounds track the number of hops?

A permutation f of M = 8 symbols is spread over 4 chunks of 4 tokens (2 key -> value pairs
each, keys assigned at random); chunk 0 holds the query [Q, s0, hops k, pad]. The answer, read
at the Q token, is f^k(s0), k = 1..4 mixed in one training set (the one-hop items teach the
lookup). Chunk encoders and messages are those of bidir/channel.py (BiLSTM, one pass per round);
every chunk sends 24 sign bits in total, in R = 1, 2, 4 or 8 rounds.

Prediction (what a protocol can do at this budget): a chunk's table is 2 x 2 x 3 = 12 bits, so
with >= 12 bits per round every chunk can broadcast its table and the query chunk makes one
lookup per round (k <= R); with 6 or 3 bits per round only a relay works (the chunk that holds
the current symbol sends its image, and the answer must come back to chunk 0: k <= R - 1).
Smallest R in {1, 2, 4, 8} that suffices: k = 1 -> 1, 2 -> 2, 3 -> 4, 4 -> 8.

    python -m bidir.pointer train --threads 6
    python -m bidir.pointer report
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Parser, cfg_name
from .data import ROOT

OUT = ROOT / "results" / "pointer"
M, CH, PAIRS, BUDGET = 8, 4, 2, 24
L = 2 * PAIRS
HOPS, RS = [1, 2, 3, 4], [1, 2, 4, 8]
Q, PAD, HOP0 = M + 2, M + 3, M + 4  # symbol s -> token s + 2; hop count k -> HOP0 + k - 1
N_WORDS, N_ROLES = HOP0 + len(HOPS), 7
SYM = int(np.log2(M))  # bits per symbol
TABLE = PAIRS * 2 * SYM  # bits of one chunk's key -> value table
SIZES = {"train": 200_000, "dev": 8_000, "test": 20_000}


def predicted(k):
    """Smallest R: table broadcast if a table fits in one round (one lookup per round), else a
    relay of one symbol per round that must also return the answer (needs >= SYM bits)."""
    ok = lambda R: (k <= R if BUDGET // R >= TABLE else
                    k <= R - 1 if BUDGET // R >= SYM else False)
    return min((R for R in RS if ok(R)), default="none")


def make(split):
    """Token ids W, roles P (1 key, 2 value, 3 query, 4 start, 5 hops, 6 pad), hops k, answers y."""
    rng = np.random.default_rng({"train": 0, "dev": 1, "test": 2}[split])
    n = SIZES[split]
    f = np.argsort(rng.random((n, M)), 1)  # a random permutation per example
    keys = np.argsort(rng.random((n, M)), 1).reshape(n, CH, PAIRS)
    vals = np.take_along_axis(f, keys.reshape(n, -1), 1).reshape(n, CH, PAIRS)
    body = np.stack([keys, vals], -1).reshape(n, CH * L) + 2
    s0, k = rng.integers(0, M, n), rng.integers(1, len(HOPS) + 1, n)
    y = s0.copy()
    for h in range(1, len(HOPS) + 1):
        y = np.where(k >= h, f[np.arange(n), y], y)
    head = np.stack([np.full(n, Q), s0 + 2, HOP0 + k - 1, np.full(n, PAD)], 1)
    W = np.concatenate([head, body], 1)
    P = np.concatenate([np.tile([3, 4, 5, 6], (n, 1)), np.tile([1, 2], (n, CH * PAIRS))], 1)
    return W, P, k, y


def blk(d, R=1, once=False):
    c = dict(kind="block", L=L, o=0, d=d, q=1, wdrop=0.0, drop=0.1)
    return dict(c, R=R, once=True) if once else dict(c, R=R) if R > 1 else c


def plan():
    C = [dict(kind="full", wdrop=0.0, drop=0.1), blk(0), blk(0, 8), blk(BUDGET, 8, once=True)]
    C += [blk(BUDGET // R, R) for R in RS]
    return {cfg_name(c): c for c in C}


class Chase(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.enc = Parser(N_WORDS, N_ROLES, c, "uas")
        dim = 256 + (0 if c["kind"] == "full" else 16 + (64 if c["d"] else 0))
        self.out = nn.Linear(dim, M)

    def forward(self, W, P):
        n = torch.full((len(W),), W.size(1), device=W.device)
        return self.out(self.enc.features(W, P, n)[:, 0])


def run(name, seed, cfg, epochs=100, patience=15, bs=256):
    path = OUT / name / f"seed{seed}.json"
    if path.exists():
        return "cached"
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    data = {s: [torch.from_numpy(a).cuda() for a in make(s)] for s in SIZES}
    model = Chase(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen, best, t0 = torch.Generator(device="cuda").manual_seed(seed), (-1.0, None, -1), time.time()

    @torch.no_grad()
    def acc(split):
        """accuracy per hop count"""
        model.eval()
        W, P, k, y = data[split]
        ok = torch.cat([model(W[i:i + 2048], P[i:i + 2048]).argmax(-1) == y[i:i + 2048]
                        for i in range(0, len(y), 2048)]).float()
        return {int(h): float(ok[k == h].mean()) for h in HOPS}

    for ep in range(epochs):
        model.train()
        W, P, _, y = data["train"]
        perm = torch.randperm(len(y), device="cuda", generator=gen)
        for i in range(0, len(y), bs):
            b = perm[i:i + bs]
            loss = Fn.cross_entropy(model(W[b], P[b]), y[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        a = np.mean(list(acc("dev").values()))
        if a > best[0]:
            best = (a, {k_: v.detach().clone() for k_, v in model.state_dict().items()}, ep)
        if ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    test = acc("test")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(name=name, cfg=cfg, seed=seed, test_acc=test,
                                    train_acc=acc("train"), dev_acc=best[0], best_epoch=best[2],
                                    epochs_run=ep + 1, seconds=time.time() - t0)))
    return "test " + " ".join(f"k{h} {a:.3f}" for h, a in test.items())


def report():
    P = plan()
    cols = [("full BiLSTM", "full"), ("0 bits", cfg_name(blk(0))),
            ("8 passes × 0", cfg_name(blk(0, 8)))] + \
           [(f"{R} × {BUDGET // R}", cfg_name(blk(BUDGET // R, R))) for R in RS] + \
           [(f"8 passes, {BUDGET} once", cfg_name(blk(BUDGET, 8, once=True)))]
    runs = {nm: [json.loads(f.read_text()) for f in sorted((OUT / nm).glob("seed*.json"))]
            for _, nm in cols}
    L_ = ["# Pointer chasing across chunks: rounds vs hops",
          "_Generated by `python -m bidir.pointer report`; do not edit by hand._\n",
          f"f = random permutation of {M} symbols, {PAIRS} key→value pairs in each of {CH} chunks "
          f"of {L} tokens; query chunk [Q, s0, k]; answer f^k(s0) at Q (chance "
          f"{100 / M:.1f}%), k = 1–{len(HOPS)} mixed in one training set. Every chunk sends "
          f"{BUDGET} sign bits in total, R × {BUDGET}/R (BiLSTM, one pass per round). Test "
          "accuracy % by hop count, mean (min–max) over seeds. *Predicted R* = smallest R in "
          "{1, 2, 4, 8} for which a protocol exists at this budget (see `bidir/pointer.py`). "
          f"Seeds per config: {sorted({len(v) for v in runs.values()})}.\n",
          "| hops k | predicted R | " + " | ".join(c for c, _ in cols) + " | best R (measured) |",
          "|---" * (len(cols) + 3) + "|"]
    tr = ["\n### Train accuracy % (same models)\n",
          "| hops k | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k in HOPS:
        cells, tcells, byR = [], [], {}
        for lab, nm in cols:
            rs = runs[nm]
            if not rs:
                cells.append("–"), tcells.append("–")
                continue
            a = [100 * r["test_acc"][str(k)] for r in rs]
            cells.append(f"{np.mean(a):.1f} ({min(a):.0f}–{max(a):.0f})")
            tcells.append(f"{np.mean([100 * r['train_acc'][str(k)] for r in rs]):.1f}")
            if lab[0].isdigit() and "×" in lab and "passes" not in lab:
                byR[int(lab.split()[0])] = np.mean(a)
        best = max(byR, key=byR.get) if byR else "–"
        L_.append(f"| {k} | {predicted(k)} | " + " | ".join(cells) + f" | {best} |")
        tr.append(f"| {k} | " + " | ".join(tcells) + " |")
    (ROOT / "REPORT_pointer.md").write_text("\n".join(L_ + tr) + "\n")
    print("\n".join(L_ + tr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "report"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    P = plan()
    jobs = [(nm, s) for s in a.seeds for nm in P]
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (j, r) in enumerate(ex.map(lambda j: (j, run(*j, P[j[0]])), jobs), 1):
            print(f"[{i}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
