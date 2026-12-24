"""E8-E10: the re-read control of bidir/reread.py for every other setting whose "once" arm reads its
message only once: RoBERTa / XLM-R, the BiLSTM on GUM, GSD and with the budget-limited decoder, and
pointer chasing. All bits are sent after pass 1; the receiver takes in those same bits after every
pass, with its own weights per pass. Predictions: RESPONSE_TO_REVIEW.md (frozen before running).

    python -m bidir.reread2 test
    python -m bidir.reread2 pt|lstm|pointer --threads N
    python -m bidir.reread2 report           # -> REPORT_reread2.md
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("P2_N", "16"), os.environ.setdefault("P2_KMAX", "6")
import numpy as np
import torch
import torch.nn as nn

from . import p0, pointer2 as P2, pretrained as PT
from .channel import batches, cfg_name, load, run
from .data import ROOT
from .reread import OUT, Reread
from .rounds import BUDGET, blk, masks, seed_ci, seed_errs

SEEDS = [0, 1, 2, 3, 4]


class RereadPt(PT.PtParser):
    def __init__(self, c, plm, arc=256):
        super().__init__(c, plm, arc)
        self.msg.register_forward_hook(lambda mod, inp, out: object.__setattr__(self, "_m1", out))
        for k in range(2, c["R"] + 1):
            delattr(self, f"msg_{k}")
            object.__setattr__(self, f"msg_{k}", lambda _summary: self._m1)


class RereadBL(p0.P0Parser):
    """Budget-limited decoder; it sees the one 128-bit message once, not R copies."""

    def __init__(self, n_words, n_upos, c, task="uas", hidden=128, arc=256):
        super().__init__(n_words, n_upos, c, task, hidden, arc)
        for k in range(2, c["R"] + 1):
            delattr(self, f"msg_{k}")
            object.__setattr__(self, f"msg_{k}", lambda _summary: self._msg)
        self.xhead = nn.Sequential(nn.Linear(c["d"] + 32, arc), nn.ReLU(), nn.Dropout(0.2))

    def score(self, h, n):
        assert all(m is self._msgs[0] for m in self._msgs) and len(self._msgs) == self.c["R"]
        self._msgs = self._msgs[:1]
        return super().score(h, n)


class RereadPointer(P2.Pointer2):
    """R blocks; the R*b bits sent after block 1 are fed in after every block (own weights)."""

    def __init__(self, c):
        super().__init__(dict(c, once=True))
        self.recv = nn.ModuleList(nn.Linear(c["R"] * c["b"], P2.D) for _ in range(c["R"]))

    def forward(self, fA, fB, v0, k):
        c, bs, per = self.c, fA.size(0), P2.LAYERS // self.c["R"]
        firstA = self.val(v0) + self.hop(k) + self.role.weight[2] + self.pos.weight[0]
        firstB = self.role.weight[3].expand(bs, -1) + self.pos.weight[0]
        xA, xB = self.embed(fA, firstA, 0), self.embed(fB, firstB, 1)
        for r in range(c["R"]):
            for layer in self.layers[r * per:(r + 1) * per]:
                xA, xB = layer(xA), layer(xB)
            if r == 0:
                mA, mB = self.send[0](xA[:, 0]), self.send[0](xB[:, 0])
            xA = torch.cat([xA[:, :1] + self.recv[r](mB)[:, None], xA[:, 1:]], 1)
            xB = torch.cat([xB[:, :1] + self.recv[r](mA)[:, None], xB[:, 1:]], 1)
        return self.out(self.norm(xA[:, 0]))


# (label, treebank, L, reread config, reread root/class, once and rounds locations)
def cells():
    out = []
    for tb, Ls in (("en_ewt", (2, 4)), ("de_gsd", (2, 4))):
        for L in Ls:
            c = blk(L, BUDGET, 4, enc="pt")
            out.append(("pt", tb, L, c, cfg_name(c) + "once_reread"))
    for tb in ("en_gum", "de_gsd"):
        c = blk(2, BUDGET, 4)
        out.append(("lstm", tb, 2, c, cfg_name(c) + "once_reread"))
    for L in (2, 4):
        c = p0.blk(L, BUDGET, 4, bl=1)
        out.append(("bl", "en_ewt", L, c, p0.name(dict(c, once=True)) + "_reread"))
    return out


def path(kind, tb, nm):
    return OUT / ("pt" if kind == "pt" else "") / ("" if tb == "en_ewt" else tb) / "uas"


def test():
    d = load("uas")
    b = next(b for b in batches(d, "dev", "uas", 8) if b["W"].size(1) >= 12)
    for kind, tb, L, c, nm in cells():
        torch.manual_seed(0)
        if kind == "pt":
            if tb != "en_ewt":
                continue
            m = RereadPt(c, PT.PLM[tb]).cuda()
            bb = next(x for x in PT.batches(PT.prepare(tb)["dev"], 8) if x["first"].size(1) >= 12)
            f = lambda: m(bb)
        else:
            m = (RereadBL if kind == "bl" else Reread)(d["n_words"], d["n_upos"], c).cuda()
            f = lambda: m(b["W"], b["P"], b["n"])
        seen, orig = [], m.read
        object.__setattr__(m, "read", lambda msg, *a: (seen.append(msg), orig(msg, *a))[1])
        S = f()
        assert len(seen) == 4 and all(torch.equal(x, seen[0]) for x in seen), nm
        assert seen[0].size(-1) == BUDGET and set(seen[0].unique().tolist()) <= {-1.0, 1.0}, nm
        S.float().logsumexp(-1).mean().backward()
        print("ok", nm, "no gradient:", [k for k, p in m.named_parameters() if p.grad is None][:6])
    c = dict(kind="chunk", R=8, b=8)
    m = RereadPointer(c).cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    fA, fB, v0, k, y = P2.sample(64, [1, 2, 3], g)
    m(fA, fB, v0, k).logsumexp(-1).mean().backward()
    hits = []
    [r.register_forward_hook(lambda mod, i, o: hits.append(i[0])) for r in m.recv]
    m.eval(), m(fA, fB, v0, k)
    assert len(hits) == 16 and all(torch.equal(x, hits[j % 2]) for j, x in enumerate(hits))
    assert hits[0].size(-1) == 64 and set(hits[0].unique().tolist()) <= {-1.0, 1.0}
    print("ok pointer; no gradient:", [k for k, p in m.named_parameters() if p.grad is None])


def pool(jobs, f, threads):
    with ThreadPoolExecutor(threads) as ex:
        for k, (j, r) in enumerate(ex.map(lambda j: (j, f(j)), jobs), 1):
            print(f"[{k}/{len(jobs)}] {j[:2]} {j[-1]} -> {r}", flush=True)


def report():
    L_ = ["# E8-E10: one exchange with a re-reading receiver, remaining settings\n",
          "_Generated by `python -m bidir.reread2 report`._ Crossing-arc error %, R = 4, 128 bits. "
          "Welch 95% intervals over seeds; positive = rounds better.\n",
          "| setting | treebank | L | seeds | once | once, re-read | 4 × 32 | once − 4×32 | "
          "**re-read − 4×32** | once − re-read |", "|---" * 10 + "|"]
    for kind, tb, L, c, nm in cells():
        fs = sorted((path(kind, tb, nm) / nm).glob("seed?.npz"))
        if not fs:
            continue
        mk = masks("uas", np.load(fs[0]), L)[0]
        err = lambda ff: np.array([100 * (1 - (z["gold"] == z["pred"])[mk].mean()) for z in map(np.load, ff)])
        if kind == "bl":
            g = lambda c: err(sorted((p0.OUT / "uas" / p0.name(c)).glob("seed?.npz")))
            a, r = g(p0.blk(L, 128, 4, once=True, bl=1)), g(p0.blk(L, 32, 4, bl=1))
        else:
            e = "pt" if kind == "pt" else None
            a = seed_errs("uas", tb, cfg_name(blk(L, 128, 4, once=True, enc=e)), mk)
            r = seed_errs("uas", tb, cfg_name(blk(L, 32, 4, enc=e)), mk)
        q = err(fs)
        L_.append(f"| {dict(pt='RoBERTa / XLM-R', lstm='BiLSTM', bl='BiLSTM, budget-limited')[kind]} | {tb} | {L} | "
                  f"{len(a)}/{len(q)}/{len(r)} | {a.mean():.1f} | {q.mean():.1f} | {r.mean():.1f} | "
                  f"{seed_ci(a, r)} | **{seed_ci(q, r)}** | {seed_ci(a, q)} |")
        L_.append(f"| per seed: re-read {q.round(1).tolist()}, rounds {r.round(1).tolist()} |" + " |" * 9)
    L_ += ["\n## Pointer chasing, one exchange re-read after each of 8 blocks (30k steps, test %)\n",
           "| bits | seed | k = 1 | 2 | 3 | 4 | 5 | 6 | largest k in training |", "|---" * 9 + "|"]
    for b in (8, 16, 32):
        for f in sorted((OUT / "pointer" / f"R8_b{b}_once_reread").glob("*.json")):
            j = json.loads(f.read_text())
            L_.append(f"| {8 * b} | {j['seed']} | " + " | ".join(f"{100 * x:.1f}" for x in j["test_acc"].values())
                      + f" | {j['kmax_reached']} |")
    (ROOT / "REPORT_reread2.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["test", "pt", "lstm", "pointer", "report"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.stage in ("test", "report"):
        return globals()[a.stage]()
    if a.stage == "pointer":
        P2.OUT, P2.Pointer2 = OUT / "pointer", RereadPointer
        jobs = [(f"R8_b{b}_once_reread", dict(kind="chunk", R=8, b=b), s) for s in (0, 1) for b in (8, 16, 32)]
        return pool(jobs, lambda j: P2.run(j[0], j[2], j[1], steps=30_000), a.threads)
    C = [x for x in cells() if (x[0] == "pt") == (a.stage == "pt")]
    if a.stage == "pt":
        PT.PtParser = RereadPt
        for tb in ("en_ewt", "de_gsd"):
            PT.prepare(tb)
        # German: 3 seeds, as in the existing arms
        jobs = [(nm, tb, c, s) for s in SEEDS for _, tb, L, c, nm in C if tb == "en_ewt" or s < 3]
        def go(j):
            try:
                return PT.run(j[0], j[3], j[2], j[1], root=path("pt", j[1], j[0]))
            except RuntimeError as e:  # NVML is broken here, so out-of-memory surfaces as its assert
                if "NVML" in str(e):
                    raise torch.OutOfMemoryError(str(e)[:80]) from None
                raise
        f = PT.share_gpu(12, go)
        pool([j for j in jobs if j[1] == "en_ewt"], f, a.threads)
        return pool([j for j in jobs if j[1] != "en_ewt"], f, 1)  # two XLM-R do not fit
    for tb in ("en_ewt", "en_gum", "de_gsd"):
        load("uas", tb)
    jobs = [(nm, tb, k, c, s) for s in SEEDS for k, tb, L, c, nm in C]
    pool(jobs, lambda j: run("uas", j[0], j[4], out=OUT, cfg=j[3], treebank=j[1],
                             model_cls=RereadBL if j[2] == "bl" else Reread)[1], a.threads)


if __name__ == "__main__":
    main()
