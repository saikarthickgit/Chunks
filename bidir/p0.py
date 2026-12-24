"""Pre-submission controls for the rounds result (BiLSTM, UD English EWT head selection).

1. Budget-limited decoder (`bl`). The standard biaffine scorer compares word states from
   different chunks with no bit limit (COMMUNICATION.md, item 1). Here a dependent's score for a
   head in ANOTHER chunk sees only what its own chunk received: the head chunk's messages (all
   rounds, 128 bits in total), the head word's slot inside its chunk and the chunk index (both
   fixed by the grid). Heads inside the dependent's own chunk use the usual biaffine scorer.
   Every score for dependent t is therefore computable at t's chunk from its own words plus the
   bits it received, so the whole parse respects the budget at inference.
2. Shuffled messages (`shuf`). Every message a chunk receives comes from another sentence of the
   batch (roll by one along the batch; batches are sorted by length, so the neighbour has a
   similar number of chunks), in training and at test. Information from b reaches b-1's later
   messages, but returns to b only after B rounds, so batches must have more than R sentences. The architecture, passes and gradient
   paths are unchanged, but the messages carry nothing about this sentence. If rounds still
   beat once, the gain is optimisation, not information.
   Every message model is also evaluated with shuffled messages at test (`shuf_*` in the json).
3. Float messages (TarMAC-style: attention receiver, continuous messages, several rounds),
   q = 0 in bidir.channel. Not budget-limited: d float32 numbers per round.
4. Message entropy on the test set (`ent_*` in the json): sum of per-bit entropies (an upper
   bound on the entropy of a chunk's 128-bit message) and the plug-in entropy of whole messages
   (bounded by log2 of the number of test chunks).

    python -m bidir.p0 train --threads 4
    python -m bidir.p0 entropy          # entropy of the saved rounds checkpoints
    python -m bidir.p0 report           # -> REPORT_p0.md
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from .channel import Parser, cfg_name, chunk_ids_np, detail, load, run
from .data import ROOT

OUT = ROOT / "results" / "p0"
SEEDS = [0, 1, 2, 3, 4]


class P0Parser(Parser):
    def __init__(self, n_words, n_upos, c, task="uas", hidden=128, arc=256):
        super().__init__(n_words, n_upos, c, task, hidden, arc)
        self.shuf_eval = False
        if c.get("bl"):
            R = c.get("R", 1)
            D = c["d"] * (1 if c.get("once") else R)  # bits a chunk sends in total
            self.slot = nn.Embedding(64, 16)
            self.xhead = nn.Sequential(nn.Linear(D + 32, arc), nn.ReLU(), nn.Dropout(0.2))
            self.U2 = nn.Parameter(torch.zeros(arc, arc))
            self.u2 = nn.Linear(arc, 1, bias=False)

    def features(self, W, P, n):
        self._msgs = []
        return super().features(W, P, n)

    def read(self, m, h, cid, C, alive, r):
        if self.c.get("shuf") or self.shuf_eval:
            # sentence b receives sentence b-1's message; b-1's round-k message depends on what
            # it received from b-2, ... so a sentence's own information could only come back
            # after B rounds: with B > R it never does
            assert m.size(0) > self.c.get("R", 1), "shuffled messages need batch > rounds"
            m = m.roll(1, 0)
        self._msgs.append(m)
        return super().read(m, h, cid, C, alive, r)

    def score(self, h, n):
        if not self.c.get("bl"):
            return super().score(h, n)
        B, T, _ = h.shape
        c, cid = self.c, self._cid
        C = (T - 1 + c["o"]) // c["L"] + 1
        M = torch.cat(self._msgs, -1) if self._msgs else h.new_zeros(B, C, 0)
        Mw = M.gather(1, cid[..., None].expand(-1, -1, M.size(-1)))  # head chunk's messages
        slot = ((torch.arange(T, device=h.device) + c["o"]) % c["L"])[None].expand(B, -1)
        xh = self.xhead(torch.cat([Mw, self.slot(slot), self.where(cid.clamp(max=63))], -1))
        dep, hd = self.dep(h), self.head(h)
        S_loc = dep @ self.U @ hd.transpose(1, 2) + self.u(hd).transpose(1, 2)
        S_x = dep @ self.U2 @ xh.transpose(1, 2) + self.u2(xh).transpose(1, 2)
        same = cid[:, :, None] == cid[:, None, :]
        root = self.root.expand(B, 1, -1)
        S_root = dep @ self.U @ root.transpose(1, 2) + self.u(root).transpose(1, 2)
        S = torch.cat([torch.where(same, S_loc, S_x), S_root], 2)
        cand = torch.arange(T + 1, device=h.device)[None]
        ok = (cand < n[:, None]) | (cand == T)
        ok = ok[:, None, :] & (cand[:, :, None] != cand[:, None, :])[:, :T, :]
        return S.masked_fill(~ok, -1e9)


# ---------------------------------------------------------------- configs
def blk(L, d, R=1, once=False, q=1, **kw):
    c = dict(kind="block", L=L, o=0, d=d, q=q)
    if R > 1:
        c.update(R=R, once=True) if once else c.update(R=R)
    return dict(c, **kw)


def name(c):
    return cfg_name(c) + "".join(f"_{k}" for k in ("bl", "shuf") if c.get(k)) + \
        (f"_lr{c['lr']}" if "lr" in c else "")


def plan():
    C = []
    for L in (2, 4):  # 1. budget-limited decoder: the headline grid at R = 4
        C += [blk(L, 0, bl=1), blk(L, 128, bl=1), blk(L, 32, 4, bl=1),
              blk(L, 128, 4, once=True, bl=1), blk(L, 0, 4, bl=1)]
    for L in (2, 4):  # 2. shuffled messages, standard decoder
        C += [blk(L, 128, shuf=1), blk(L, 32, 4, shuf=1), blk(L, 128, 4, once=True, shuf=1)]
    for L in (2, 4):  # 3. float messages (TarMAC-style)
        C += [blk(L, 128, q=0), blk(L, 128, 4, q=0), blk(L, 32, 4, q=0),
              blk(L, 128, 4, once=True, q=0)]
    return {name(c): c for c in C}


# ---------------------------------------------------------------- measurements
def cross_err(z, c):
    keep = z["gold"] >= 0
    cross = keep & (chunk_ids_np(c, z["dep"], z["n"]) != chunk_ids_np(c, np.maximum(z["gold"], 0),
                                                                       z["n"]))
    return float(100 * (1 - (z["gold"] == z["pred"])[cross].mean()))


def bit_entropy(msgs):
    """msgs: (N, D) in {-1, +1}. Sum of per-bit entropies, plug-in entropy of whole messages."""
    p = (msgs > 0).mean(0)
    hb = -(p * np.log2(np.clip(p, 1e-12, 1)) + (1 - p) * np.log2(np.clip(1 - p, 1e-12, 1)))
    _, cnt = np.unique(msgs > 0, axis=0, return_counts=True)
    q = cnt / cnt.sum()
    return float(hb.sum()), float(-(q * np.log2(q)).sum()), len(msgs)


def chow_liu(msgs):
    """Entropy of the best tree-structured approximation of the bit distribution: sum of bit
    entropies minus the mutual information on a maximum spanning tree. An upper bound on the
    joint entropy (tighter than the sum of bit entropies) that is estimable from few samples."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    x = (msgs > 0).astype(np.float64)
    N, D = x.shape
    p1 = x.mean(0)
    h = lambda p: -(p * np.log2(np.clip(p, 1e-12, 1)))
    hb = h(p1) + h(1 - p1)
    p11 = x.T @ x / N
    p10, p01 = p1[:, None] - p11, p1[None, :] - p11
    p00 = 1 - p11 - p10 - p01
    hj = sum(h(np.clip(q, 0, 1)) for q in (p11, p10, p01, p00))
    mi = np.clip(hb[:, None] + hb[None, :] - hj, 0, None)
    np.fill_diagonal(mi, 0)
    tree = minimum_spanning_tree(-(mi + 1e-9) * (1 - np.eye(D))).toarray()
    return float(hb.sum() - mi[tree != 0].sum())


@torch.no_grad()
def messages(model, d):
    """Every alive test chunk's messages over all rounds, concatenated: (N, D)."""
    from .channel import batches
    model.eval()
    out = []
    for b in batches(d, "test", "uas", 256):
        model.features(b["W"], b["P"], b["n"])
        if not model._msgs:
            return None
        M = torch.cat(model._msgs, -1)
        out.append(M[model._alive].cpu().numpy())
    return np.concatenate(out)


def extra(model, d):
    c = model.c
    z = detail(model, d)
    r = dict(cross_err=cross_err(z, c))
    if c.get("d"):
        model.shuf_eval = True
        zs = detail(model, d)
        model.shuf_eval = False
        ok = zs["gold"] == zs["pred"]
        r.update(shuf_test_acc=float(ok.mean()), shuf_cross_err=cross_err(zs, c))
        if c.get("q") == 1 and not c.get("shuf"):
            M = messages(model, d)
            r["ent_bits"], r["ent_plugin"], r["ent_n"] = bit_entropy(M)
    return r


def entropy_existing():
    """Message entropy of the saved rounds checkpoints (results/rounds/uas/*_R*/seed*.pt)."""
    from .rounds import OUT as ROUT, plan as rplan
    d, P, res = load("uas"), rplan(), {}
    for nm, c in P.items():
        if not c.get("d") or c.get("once"):
            continue
        for f in sorted((ROUT / "uas" / nm).glob("seed?.pt")):
            m = P0Parser(d["n_words"], d["n_upos"], c, "uas").cuda()
            m.load_state_dict(torch.load(f))
            M = messages(m, d)
            hb, hp, N = bit_entropy(M)
            rnd = [chow_liu(M[:, k * c["d"]:(k + 1) * c["d"]]) for k in range(c.get("R", 1))]
            res.setdefault(nm, []).append(dict(seed=int(f.stem[4:]), bits=hb, plugin=hp, n=N,
                                               tree=chow_liu(M), tree_per_round=rnd))
            print(nm, f.stem, f"{hb:.1f} tree {res[nm][-1]['tree']:.1f} {hp:.1f} n={N}",
                  flush=True)
    (OUT / "entropy_rounds.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "entropy", "report"])
    ap.add_argument("--only", nargs="*", help="config-name substrings")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "entropy":
        return entropy_existing()
    if a.stage == "report":
        from .p0_report import report
        return report()
    load("uas")
    P = plan()
    jobs = [(nm, s) for s in a.seeds for nm in P
            if not a.only or any(o in nm for o in a.only)]
    f = lambda j: (j, run("uas", j[0], j[1], out=OUT, cfg=P[j[0]], model_cls=P0Parser,
                          extra=extra)[1])
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
