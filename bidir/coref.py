"""Rounds or bandwidth on long inputs: antecedent selection over whole documents (UD English GUM).

Each GUM document (median ~1,000 words) is one input, cut into blocks of L = 64 or 256 words;
the chunk encoders and messages are those of bidir/channel.py (BiLSTM or transformer). Gold
mentions come from GUM's coreference brackets (MISC Entity=). For every anaphor (a mention with
an earlier mention of the same entity), the model scores all earlier mentions and is right when
its top choice is coreferent. *Crossing* = no coreferent earlier mention starts in the
anaphor's chunk, so the answer must come through the messages.

Every chunk sends 128 sign bits in total, in 1 or 4 rounds; controls as in bidir/rounds.py
(4 passes with the bits sent once; BiLSTM: 4 passes with no message).

    python -m bidir.coref train --threads 4 [--enc tf]
    python -m bidir.coref report
"""
import argparse
import json
import pickle
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import conllu
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Parser, cfg_name
from .data import DATA, ROOT, Vocab
from .rounds import BUDGET, blk, full

OUT = ROOT / "results" / "coref"
CACHE = ROOT / "data" / "cache" / "en_gum_coref.pkl"
CL = [64, 256]
N_BOOT = 2000


def read_docs(split):
    docs, cur = [], None
    with open(DATA / f"en_gum-ud-{split}.conllu", encoding="utf-8") as f:
        for tl in conllu.parse_incr(f):
            if cur is None or "newdoc id" in tl.metadata:
                cur, stack = {"words": [], "upos": [], "ments": []}, {}
                docs.append(cur)
            for t in tl:
                if not isinstance(t["id"], int):
                    continue
                i = len(cur["words"])
                cur["words"].append(t["form"].lower())
                cur["upos"].append(t["upos"])
                ent = (t["misc"] or {}).get("Entity") or ""
                for m in re.finditer(r"\((\d+)[^()]*(\))?|(\d+)\)", ent):
                    if m.group(1) and m.group(2):  # single-word mention
                        cur["ments"].append((i, i, int(m.group(1))))
                    elif m.group(1):
                        stack.setdefault(m.group(1), []).append(i)
                    else:
                        cur["ments"].append((stack[m.group(3)].pop(), i, int(m.group(3))))
    for d in docs:
        d["ments"] = sorted(set(d["ments"]))
    return docs


def prepare():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    tb = {s: read_docs(s) for s in ("train", "dev", "test")}
    vocab = Vocab(tb["train"])
    d = {"n_words": len(vocab.w) + 2, "n_upos": len(vocab.p) + 1}
    for split, docs in tb.items():
        d[split] = []
        for doc in docs:
            M = np.array(doc["ments"], dtype=np.int64).reshape(-1, 3)
            d[split].append((*vocab.encode(doc), M))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(d))
    return d


def plan(enc=None):
    C = [full(enc)]
    for L in CL:
        C += [blk(L, 0, enc=enc), blk(L, BUDGET, enc=enc), blk(L, BUDGET // 4, 4, enc=enc)]
        C += [blk(L, BUDGET, 4, once=True, enc=enc)] + ([] if enc else [blk(L, 0, 4)])
    return {cfg_name(c): c for c in C}


class Coref(nn.Module):
    def __init__(self, n_words, n_upos, c, arc=256):
        super().__init__()
        self.c, self.enc = c, Parser(n_words, n_upos, c, "uas")
        dim = 256 + (0 if c["kind"] == "full" else 16 + (64 if c["d"] else 0))
        self.ment = nn.Sequential(nn.Linear(2 * dim, arc), nn.ReLU(), nn.Dropout(0.2))
        self.U = nn.Parameter(torch.zeros(arc, arc))
        self.u = nn.Linear(arc, 1, bias=False)
        self.dist = nn.Embedding(12, 1)  # log2 bucket of the token distance

    def forward(self, W, P, M):
        """(K, K) scores of mention j as the antecedent of mention i (j < i only)."""
        n = torch.tensor([W.size(1)], device=W.device)
        h = self.enc.features(W, P, n)[0]
        a = self.ment(torch.cat([h[M[:, 0]], h[M[:, 1]]], -1))
        S = a @ self.U @ a.T + self.u(a).T
        gap = (M[:, None, 0] - M[None, :, 0]).clamp(min=1).float().log2().long().clamp(max=11)
        S = S + self.dist(gap).squeeze(-1)
        K = len(M)
        return S.masked_fill(~torch.ones(K, K, dtype=torch.bool, device=W.device).tril(-1), -1e9)


def doc_tensors(doc):
    w, p, M = doc
    W = torch.tensor([w]).cuda()
    P = torch.tensor([p]).cuda()
    M = torch.from_numpy(M).cuda()
    gold = (M[:, None, 2] == M[None, :, 2]).tril(-1)  # earlier coreferent mentions
    return W, P, M, gold


def step(model, doc):
    W, P, M, gold = doc_tensors(doc)
    ana = gold.any(1)
    if not ana.any():
        return None, 0, 0, None
    S = model(W, P, M)[ana]
    g = gold[ana]
    loss = (S.logsumexp(-1) - S.masked_fill(~g, -1e9).logsumexp(-1)).mean()
    ok = g.gather(1, S.argmax(-1, keepdim=True)).squeeze(1)
    return loss, ok.sum().item(), len(ok), (ana, ok, M, gold)


@torch.no_grad()
def evaluate(model, docs):
    model.eval()
    c = t = 0
    for doc in docs:
        _, ci, ti, _ = step(model, doc)
        c, t = c + ci, t + ti
    return c / t


@torch.no_grad()
def detail(model, docs):
    """Per test anaphor: document, its start, the start of its nearest coreferent mention."""
    model.eval()
    out = {k: [] for k in ("doc", "start", "near", "ok", "n")}
    for k, doc in enumerate(docs):
        _, _, _, (ana, ok, M, gold) = step(model, doc)
        idx = ana.nonzero().squeeze(1)
        near = torch.where(gold[idx], M[None, :, 0], -1).max(1).values
        out["doc"].append(np.full(len(idx), k))
        out["start"].append(M[idx, 0].cpu().numpy())
        out["near"].append(near.cpu().numpy())
        out["ok"].append(ok.cpu().numpy())
        out["n"].append(np.full(len(idx), len(doc[0])))
    return {k: np.concatenate(v) for k, v in out.items()}


def run(name, seed, cfg, epochs=80, patience=10):
    path = OUT / name / f"seed{seed}.npz"
    if path.exists():
        return "cached"
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    d = prepare()
    model = Coref(d["n_words"], d["n_upos"], cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3))
    rng, best, t0 = random.Random(seed), (-1.0, None, -1), time.time()
    for ep in range(epochs):
        model.train()
        order = list(range(len(d["train"])))
        rng.shuffle(order)
        for i in order:
            loss = step(model, d["train"][i])[0]
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        acc = evaluate(model, d["dev"])
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        if ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    test = evaluate(model, d["test"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **detail(model, d["test"]))
    path.with_suffix(".json").write_text(json.dumps(dict(
        name=name, cfg=cfg, seed=seed, test_acc=test, dev_acc=best[0], best_epoch=best[2],
        epochs_run=ep + 1, seconds=time.time() - t0)))
    return f"test {test:.4f}"


# ---------------------------------------------------------------- report
def items(name):
    fs = sorted((OUT / name).glob("seed?.npz"))
    if not fs:
        return None, None, 0
    zs = [np.load(f) for f in fs]
    return np.mean([z["ok"] for z in zs], 0), zs[0], len(fs)


def report():
    rng = np.random.default_rng(0)
    L_ = ["# Rounds or bandwidth on long inputs: antecedent selection over whole documents",
          "_Generated by `python -m bidir.coref report`; do not edit by hand._\n",
          "UD English GUM (r2.14) coreference, gold mentions; one input = one document (test: 26 "
          "documents, median 937 words). Error % on test anaphors = top-scored earlier mention is "
          "not coreferent, seed-averaged per anaphor. *Crossing* = no coreferent earlier mention "
          "starts in the anaphor's chunk. Every chunk sends 128 sign bits in total. Effects are "
          "differences of error % (positive = the second model is better) with 95% "
          "document-bootstrap CIs (only 26 documents, so CIs are wide). Code: `bidir/coref.py`.\n"]
    for enc, title in ((None, "BiLSTM"), ("tf", "Transformer (8 layers, rounds every 8/R layers)")):
        P = plan(enc)
        okF, z, nF = items(cfg_name(full(enc)))
        if okF is None:
            continue
        doc = z["doc"]
        W = np.stack([np.bincount(rng.integers(0, doc.max() + 1, doc.max() + 1),
                                  minlength=doc.max() + 1)[doc] for _ in range(N_BOOT)])

        def eff(a, b, mk):
            if a is None or b is None:
                return "–"
            x = (b - a)[mk]
            bs = (W[:, mk] * x).sum(1) / W[:, mk].sum(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            return f"{100 * x.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"

        err = lambda ok, mk: "–" if ok is None else f"{100 * (1 - ok[mk].mean()):.1f}"
        L_ += [f"\n## {title}\n",
               "| chunk | anaphors | n | seeds | 1 × 0 | 1 × 128 | 2 × 64 | 4 × 32 | 8 × 16 | "
               "4 passes, 128 once | 4 × 0 | full | interaction: once − 4×32 | "
               "1×128 − 4×32 |", "|---" * 14 + "|"]
        for L in CL:
            nm = lambda d, R=1, once=False: cfg_name(blk(L, d, R, once, enc))
            ok = {k: items(v)[0] for k, v in (
                ("0", nm(0)), ("128", nm(BUDGET)), ("2", nm(64, 2)), ("4", nm(32, 4)),
                ("8", nm(16, 8)), ("once", nm(BUDGET, 4, True)), ("d4", nm(0, 4)))}
            ns = items(nm(32, 4))[2]
            if not ns:
                continue
            cross = (z["near"] // L) != (z["start"] // L)
            for lab, mk in (("crossing", cross), ("within", ~cross)):
                L_.append(f"| {L} | {lab} | {mk.sum()} | {ns} | " + " | ".join(
                    err(ok[k], mk) for k in ("0", "128", "2", "4", "8", "once")) +
                    f" | {'–' if enc else err(ok['d4'], mk)} | {err(okF, mk)} | "
                    f"{eff(ok['once'], ok['4'], mk)} | {eff(ok['128'], ok['4'], mk)} |")
        L_.append(f"\nFull model: {nF} seeds. Configs: {len(P)}.")
    (ROOT / "REPORT_coref.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "report"])
    ap.add_argument("--enc", choices=["tf"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    prepare()
    P = plan(a.enc)
    jobs = [(nm, s) for s in a.seeds for nm in P]
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(lambda j: (j, run(*j, P[j[0]])), jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
