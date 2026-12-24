"""Part A: edge existence on UD (tests 1-7). One run = (negatives, design, seed).

    python -m bidir.edge --neg random hard --designs full split_seam_p0.5 --seeds 0 1 2 --jobs 4
"""
import argparse
import json
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn.functional as Fn

from .data import ROOT, Vocab, edge_pairs, load_treebank
from .encoders import DESIGNS, Encoder, PairModel

OUT = ROOT / "results" / "edge"
CACHE = ROOT / "data" / "cache"


def prepare(treebank, neg):
    path = CACHE / f"{treebank}_{neg}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    tb = load_treebank(treebank)
    vocab = Vocab(tb["train"])
    d = {"n_words": len(vocab.w) + 2, "n_upos": len(vocab.p) + 1}
    for split, sents in tb.items():
        d[split] = {
            "enc": [vocab.encode(s) for s in sents],
            "pairs": np.array(edge_pairs(sents, neg, seed={"train": 0, "dev": 1, "test": 2}[split]),
                              dtype=np.int64),
        }
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(d))
    return d


def batches(split, bs, shuffle, rng):
    """Yield (sentence ids, rows of split['pairs']) grouped by length-sorted sentence buckets."""
    enc, pairs = split["enc"], split["pairs"]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(groups)
    by_sent = {}
    for r, si in enumerate(pairs[:, 0]):
        by_sent.setdefault(int(si), []).append(r)
    for g in groups:
        rows = [r for si in g for r in by_sent.get(si, [])]
        if rows:
            yield g, np.array(rows)


def tensorize(split, sids, rows, dev):
    enc = [split["enc"][s] for s in sids]
    T = max(len(w) for w, _ in enc)
    W = torch.zeros(len(enc), T, dtype=torch.long)
    P = torch.zeros(len(enc), T, dtype=torch.long)
    for k, (w, p) in enumerate(enc):
        W[k, :len(w)], P[k, :len(p)] = torch.tensor(w), torch.tensor(p)
    n = torch.tensor([len(w) for w, _ in enc])
    pos = {s: k for k, s in enumerate(sids)}
    pr = split["pairs"][rows]
    b = torch.tensor([pos[int(s)] for s in pr[:, 0]])
    to = lambda t: t.to(dev)
    return to(W), to(P), to(n), to(b), to(torch.from_numpy(pr[:, 1])), \
        to(torch.from_numpy(pr[:, 2])), to(torch.from_numpy(pr[:, 3]).float())


@torch.no_grad()
def predict(model, split, dev, bs=128):
    model.eval()
    probs = np.zeros(len(split["pairs"]), dtype=np.float32)
    for sids, rows in batches(split, bs, False, None):
        W, P, n, b, i, j, _ = tensorize(split, sids, rows, dev)
        probs[rows] = torch.sigmoid(model(W, P, n, b, i, j)).cpu().numpy()
    return probs


def run(treebank, neg, design, seed, epochs=8, lr=1e-3, bs=32):
    out = OUT / treebank / neg / design / f"seed{seed}.npz"
    if out.exists():
        return str(out), "cached"
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = prepare(treebank, neg)
    model = PairModel(Encoder(d["n_words"], d["n_upos"], **DESIGNS[design])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng, best, t0 = random.Random(seed), (-1.0, None, -1), time.time()
    for ep in range(epochs):
        model.train()
        for sids, rows in batches(d["train"], bs, True, rng):
            W, P, n, b, i, j, y = tensorize(d["train"], sids, rows, dev)
            loss = Fn.binary_cross_entropy_with_logits(model(W, P, n, b, i, j), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        dacc = float(((predict(model, d["dev"], dev) > 0.5) == d["dev"]["pairs"][:, 3]).mean())
        if dacc > best[0]:
            best = (dacc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    probs = predict(model, d["test"], dev)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, prob=probs)
    (out.with_suffix(".json")).write_text(json.dumps({
        "treebank": treebank, "neg": neg, "design": design, "seed": seed, "dev_acc": best[0],
        "best_epoch": best[2], "test_acc": float(((probs > 0.5) == d["test"]["pairs"][:, 3]).mean()),
        "params": sum(p.numel() for p in model.parameters()), "seconds": time.time() - t0}))
    return str(out), f"test {((probs > 0.5) == d['test']['pairs'][:, 3]).mean():.4f}"


# Designs each test needs (union is what run_all trains).
PLAN = {
    "random": ["full", "full_small", "fwd", "bwd",
               "split_none_p0.5", "split_seam_p0.5", "split_ctrl_p0.5", "fwd2_none_p0.5",
               "fwd2_seam_p0.5"] + [f"split_overlap_p{p}" for p in (0.1, 0.25, 0.5, 0.75, 0.9)],
    "hard": ["full", "full_small", "fwd", "bwd", "split_none_p0.5", "fwd2_none_p0.5",
             "fwd2_seam_p0.5", "split_overlap_p0.5"]
            + [f"split_seam_p{p}" for p in (0.1, 0.25, 0.5, 0.75, 0.9)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treebank", default="en_ewt")
    ap.add_argument("--neg", nargs="+", default=["random", "hard"])
    ap.add_argument("--designs", nargs="*", help="default: PLAN[neg]")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    for neg in a.neg:  # build caches before forking
        prepare(a.treebank, neg)
    jobs = [(a.treebank, neg, dsg, s) for neg in a.neg for dsg in (a.designs or PLAN[neg])
            for s in a.seeds]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(run, *j, epochs=a.epochs): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)}] {futs[f]} -> {f.result()[1]}", flush=True)


if __name__ == "__main__":
    main()
