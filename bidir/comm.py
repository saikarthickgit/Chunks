"""How many bits must cross the seam? Split readers as a two-party communication protocol.

Alice reads the left half [0, s) forward and holds the query; Bob reads the right half [s, n)
backward and can only send a message of b bits (sign of a linear map of his final state, trained
with a straight-through estimator). The classifier sees [Alice's state at the target; Alice's
final state; message]. "cont" replaces the b bits with b real numbers (no information limit).

Synthetic tasks with known one-way (Bob -> Alice) communication cost, n = 64, s = 32:
  clue     sense of 'bank' (Alice) set by the single clue on Bob's side            1 bit
  nearest  Alice holds 'bank' and one clue; Bob holds an opposite clue; the nearer
           one wins, so Bob must send its position                              log2 32 = 5 bits
  disj     Alice and Bob each hold 3 of 16 symbols; do the sets intersect?      ceil(log2 C(16,3)) = 10 bits
  indexV   Alice holds symbol q, Bob a random subset of V symbols; is q in it? V bits (V = 4, 8, 16)
  (disj is kept for reference but is not learned by these LSTMs even without a seam: 51% with
   100k examples, so it is left out of the default plan)
Real tasks: UPOS tags of the left-half words (EWT), IMDB sentiment (first 512 words).

    python -m bidir.comm acc --jobs 4
    python -m bidir.comm report
"""
import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .data import ROOT
from .encoders import Head, at, run_segment
from .wsd import FILLER, SENSES

OUT = ROOT / "results" / "comm"
N, S, NSYM = 64, 32, 16
PREDICTED = {"clue": 1, "nearest": 5, "index4": 4, "index8": 8, "index16": 16}
EXTRA_TASKS = {"disj": math.ceil(math.log2(math.comb(NSYM, 3)))}
SYMS = [f"s{i}" for i in range(NSYM)]
CLUES = SENSES["bank"]
VOCAB = ["<pad>", "<unk>"] + FILLER + ["bank"] + CLUES[0] + CLUES[1] + SYMS
WID = {w: i for i, w in enumerate(VOCAB)}
BITS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
CONT = [4, 64]


# ---------------------------------------------------------------- synthetic tasks
def _fill(rng):
    return [rng.choice(FILLER) for _ in range(N)]


def gen(task, rng):
    w = _fill(rng)
    if task == "clue":
        t, c, y = rng.randrange(S), rng.randrange(S, N), rng.randrange(2)
        w[t], w[c] = "bank", rng.choice(CLUES[y])
    elif task == "nearest":
        while True:
            t, pl, pr = rng.randrange(S), rng.randrange(S), rng.randrange(S, N)
            if pl != t and abs(pl - t) != abs(pr - t):
                break
        sl = rng.randrange(2)
        w[t], w[pl], w[pr] = "bank", rng.choice(CLUES[sl]), rng.choice(CLUES[1 - sl])
        y = sl if abs(pl - t) < abs(pr - t) else 1 - sl
    elif task == "disj":
        a, b = rng.sample(range(NSYM), 3), rng.sample(range(NSYM), 3)
        for sym, pos in zip(a, rng.sample(range(S), 3)):
            w[pos] = SYMS[sym]
        for sym, pos in zip(b, rng.sample(range(S, N), 3)):
            w[pos] = SYMS[sym]
        t, y = S - 1, int(bool(set(a) & set(b)))
    elif task.startswith("index"):
        V = int(task[5:])
        q, t = rng.randrange(V), rng.randrange(S)
        subset = [i for i in range(V) if rng.random() < 0.5]
        for sym, pos in zip(subset, rng.sample(range(S, N), len(subset))):
            w[pos] = SYMS[sym]
        w[t], y = SYMS[q], int(q in subset)
    else:
        raise ValueError(task)
    return [WID[x] for x in w], t, y


def synth(task, k, seed):
    rng = random.Random(seed)
    xs = [gen(task, rng) for _ in range(k)]
    W = torch.tensor([x[0] for x in xs])
    return dict(W=W, n=torch.full((k,), N), s=torch.full((k,), S),
                t=torch.tensor([x[1] for x in xs]), y=torch.tensor([x[2] for x in xs]))


# ---------------------------------------------------------------- model
class Channel(nn.Module):
    def __init__(self, hidden, kind, size):
        super().__init__()
        self.kind, self.size = kind, size
        self.proj = nn.Linear(hidden, size) if size else None

    def forward(self, h):
        if not self.size:
            return h.new_zeros(h.size(0), 0)
        z = self.proj(h)
        if self.kind == "cont":
            return z
        soft = torch.tanh(z)
        return soft + (torch.sign(z) - soft).detach()  # exactly b bits forward, STE backward


class Protocol(nn.Module):
    """kind = bits | cont (split with a b-sized message) or full (BiLSTM over the whole input)."""

    def __init__(self, n_words, kind, size, n_out, hidden=128, wdim=100):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(n_words, wdim, padding_idx=0)
        self.alice = nn.LSTM(wdim, hidden, batch_first=True)
        self.bob = nn.LSTM(wdim, hidden, batch_first=True)
        self.chan = Channel(hidden, kind, size) if kind != "full" else None
        d = 3 * hidden if kind == "full" else 2 * hidden + size
        self.head = Head(d, n_out)

    def states(self, W, n, s):
        x = self.emb(W)
        zero = torch.zeros_like(n)
        if self.kind == "full":
            F = run_segment(self.alice, x, zero, n, False)[0]
            B = run_segment(self.bob, x, zero, n, True)[0]
            return F, B, at(F, n - 1)
        F, f_last = run_segment(self.alice, x, zero, s, False)
        B, b_last = run_segment(self.bob, x, s, n, True)
        return F, self.chan(b_last), f_last

    def token_input(self, F, msg, f_last, t):
        if self.kind == "full":  # msg holds the backward states here
            return torch.cat([at(F, t), at(msg, t), f_last], -1)
        return torch.cat([at(F, t), f_last, msg], -1)


# ---------------------------------------------------------------- tasks: data + steps
def batches_synth(d, bs, rng=None):
    idx = list(range(len(d["y"])))
    if rng:
        rng.shuffle(idx)
    for k in range(0, len(idx), bs):
        i = torch.tensor(idx[k:k + bs])
        yield {key: v[i] for key, v in d.items()}


# 100k examples and lr 1e-3 are needed for index16 even without a seam (tuned on seed 0)
SYNTH = dict(n_train=100000, epochs=30, lr=1e-3)


def synth_task(task):
    def data(seed):
        return (synth(task, SYNTH["n_train"], seed), synth(task, 3000, seed + 1),
                synth(task, 5000, seed + 2))

    def step(model, b, dev):
        b = {k: v.to(dev) for k, v in b.items()}
        F, msg, f_last = model.states(b["W"], b["n"], b["s"])
        logits = model.head(model.token_input(F, msg, f_last, b["t"]))
        return Fn.cross_entropy(logits, b["y"]), (logits.argmax(-1) == b["y"]).sum().item(), \
            len(b["y"])

    return dict(data=data, step=step, batches=batches_synth, n_words=len(VOCAB), n_out=2,
                epochs=SYNTH["epochs"], bs=64, lr=SYNTH["lr"], patience=3, stop_at=0.995)


def upos_task():
    """Tag every left-half word of an EWT sentence; Bob holds the right half."""
    from .edge import prepare

    def data(seed):
        d = prepare("en_ewt", "random")
        out = []
        for split in ("train", "dev", "test"):
            enc = [e for e in d[split]["enc"] if len(e[0]) >= 4]
            out.append(enc)
        return out

    def batches(enc, bs, rng=None):
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
        if rng:
            rng.shuffle(groups)
        for g in groups:
            T = max(len(enc[i][0]) for i in g)
            W = torch.zeros(len(g), T, dtype=torch.long)
            P = torch.zeros(len(g), T, dtype=torch.long)
            for k, i in enumerate(g):
                W[k, :len(enc[i][0])] = torch.tensor(enc[i][0])
                P[k, :len(enc[i][1])] = torch.tensor(enc[i][1])
            n = torch.tensor([len(enc[i][0]) for i in g])
            yield dict(W=W, P=P, n=n, s=(n // 2))

    def step(model, b, dev):
        b = {k: v.to(dev) for k, v in b.items()}
        F, msg, f_last = model.states(b["W"], b["n"], b["s"])
        T = b["W"].size(1)
        tok = torch.arange(T, device=dev)[None].expand(len(b["n"]), -1)
        mask = tok < b["s"][:, None]  # left-half words only
        bi, ti = mask.nonzero(as_tuple=True)
        if model.kind == "full":
            inp = torch.cat([F[bi, ti], msg[bi, ti], f_last[bi]], -1)
        else:
            inp = torch.cat([F[bi, ti], f_last[bi], msg[bi]], -1)
        logits = model.head(inp)
        y = b["P"][bi, ti]
        return Fn.cross_entropy(logits, y), (logits.argmax(-1) == y).sum().item(), len(y)

    from .edge import prepare as _p
    d = _p("en_ewt", "random")
    return dict(data=data, step=step, batches=batches, n_words=d["n_words"],
                n_out=d["n_upos"], epochs=8, bs=32)


def imdb_task(maxlen=512):
    from .longdoc import prepare

    def data(seed):
        d = prepare()
        return [[(toks[:maxlen], y) for toks, y in d[s] if len(toks) >= 4]
                for s in ("train", "dev", "test")]

    def batches(docs, bs, rng=None):
        order = sorted(range(len(docs)), key=lambda i: len(docs[i][0]))
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
        if rng:
            rng.shuffle(groups)
        for g in groups:
            T = max(len(docs[i][0]) for i in g)
            W = torch.zeros(len(g), T, dtype=torch.long)
            for k, i in enumerate(g):
                W[k, :len(docs[i][0])] = torch.tensor(docs[i][0])
            n = torch.tensor([len(docs[i][0]) for i in g])
            yield dict(W=W, n=n, s=n // 2, y=torch.tensor([docs[i][1] for i in g]))

    def step(model, b, dev):
        b = {k: v.to(dev) for k, v in b.items()}
        F, msg, f_last = model.states(b["W"], b["n"], b["s"])
        t = b["s"] - 1  # Alice's last word
        logits = model.head(model.token_input(F, msg, f_last, t))
        return Fn.cross_entropy(logits, b["y"]), (logits.argmax(-1) == b["y"]).sum().item(), \
            len(b["y"])

    from .longdoc import prepare as _p
    return dict(data=data, step=step, batches=batches, n_words=_p()["n_words"], n_out=2,
                epochs=5, bs=32)


def get_task(name):
    if name in PREDICTED or name in EXTRA_TASKS:
        return synth_task(name)
    return {"upos": upos_task, "imdb": imdb_task}[name]()


# ---------------------------------------------------------------- runs
@torch.no_grad()
def evaluate(model, T, d, dev):
    model.eval()
    c = t = 0
    for b in T["batches"](d, 256):
        _, ci, ti = T["step"](model, b, dev)
        c, t = c + ci, t + ti
    return c / t


def run(task, kind, size, seed):
    path = OUT / task / f"{kind}{size}" / f"seed{seed}.json"
    if path.exists():
        return str(path), "cached"
    torch.manual_seed(seed), random.seed(seed)
    T = get_task(task)
    tr, dv, te = T["data"](1000 * seed)
    model = Protocol(T["n_words"], kind, size, T["n_out"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=T.get("lr", 1e-3))
    rng, best = random.Random(seed), (-1.0, None, -1)
    for ep in range(T["epochs"]):
        model.train()
        for b in T["batches"](tr, T["bs"], rng):
            loss = T["step"](model, b, "cuda")[0]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        acc = evaluate(model, T, dv, "cuda")
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        if acc >= T.get("stop_at", 2) or ep - best[2] >= T.get("patience", 10**6):
            break  # early stopping (synthetic tasks only)
    model.load_state_dict(best[1])
    test = evaluate(model, T, te, "cuda")
    sub = {k: v[:5000] for k, v in tr.items()} if task in PREDICTED else tr[:3000]
    train = evaluate(model, T, sub, "cuda")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(task=task, kind=kind, size=size, seed=seed, test_acc=test,
                                    dev_acc=best[0], train_acc=train, best_epoch=best[2],
                                    epochs_run=ep + 1)))
    return str(path), f"test {test:.4f}"


def plan(tasks):
    jobs = []
    for task in tasks:
        real = task not in PREDICTED
        bits = [0, 1, 2, 4, 8, 16, 32, 64] if real else BITS
        cont = [] if real else CONT
        jobs += [(task, "bits", b) for b in bits] + [(task, "cont", c) for c in cont]
        jobs += [(task, "full", 0)]
    return jobs


# ---------------------------------------------------------------- report
def knee(curve, ceiling, floor, frac=0.95):
    """Smallest message size whose accuracy closes `frac` of the gap from no message (floor)
    to the best split accuracy (ceiling)."""
    target = floor + frac * (ceiling - floor)
    for size, a in sorted(curve.items()):
        if a >= target:
            return size
    return None


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = {}
    for f in OUT.glob("*/*/seed*.json"):
        r = json.loads(f.read_text())
        res.setdefault((r["task"], r["kind"], r["size"]), []).append(r)
    tasks = [t for t in list(PREDICTED) + ["upos", "imdb"] if any(k[0] == t for k in res)]
    m = lambda rs, key="test_acc": 100 * np.mean([r[key] for r in rs])
    L = ["# How many bits must cross the seam?", "_Generated by `python -m bidir.comm report`._\n",
         "Alice reads the left half and holds the query; Bob reads the right half and sends a "
         "message of b bits (binary, straight-through estimator). *cont* = b real numbers "
         "instead of bits. *full* = BiLSTM over the whole input (no seam). Accuracy % = mean over "
         "seeds at the best dev epoch. **Knee** = smallest b closing 95% of the gap between no "
         "message (b = 0) and the best message size.\n"]
    rows = []
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 3.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        bits = {k[2]: m(v) for k, v in res.items() if k[0] == task and k[1] == "bits"}
        cont = {k[2]: m(v) for k, v in res.items() if k[0] == task and k[1] == "cont"}
        full = res.get((task, "full", 0))
        floor, ceil = bits.get(0, 50.0), max(bits.values())
        kb = knee(bits, ceil, floor)
        nseeds = min(len(v) for k, v in res.items() if k[0] == task)
        rows.append([task, PREDICTED.get(task, "?"), kb, f"{floor:.1f}", f"{ceil:.1f}",
                     f"{m(full):.1f}" if full else "–", nseeds])
        xs = sorted(k for k in bits if k > 0)
        ax.plot(xs, [bits[x] for x in xs], "o-", label="b bits")
        if cont:
            xc = sorted(cont)
            ax.plot(xc, [cont[x] for x in xc], "s--", label="b real numbers", alpha=0.7)
        ax.axhline(floor, color="grey", ls=":", label="no message")
        if full:
            ax.axhline(m(full), color="k", ls="-.", label="full BiLSTM")
        if task in PREDICTED:
            ax.axvline(PREDICTED[task], color="C3", alpha=0.5, label="predicted bits")
        ax.set_xscale("log", base=2)
        ax.set_title(task)
        ax.set_xlabel("message size b")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("accuracy %")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "comm_curves.png", dpi=150)
    L += ["| task | predicted bits | measured knee (bits) | no message | best message | "
          "full BiLSTM | seeds |", "|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    for task in tasks:
        sizes = sorted({k[2] for k in res if k[0] == task and k[1] in ("bits", "cont")})
        L += [f"\n### {task}\n", "| b | bits: test | bits: train | real numbers: test |",
              "|---|---|---|---|"]
        for b in sizes:
            rb, rc = res.get((task, "bits", b)), res.get((task, "cont", b))
            L.append(f"| {b} | {m(rb):.1f} | {m(rb, 'train_acc'):.1f} | "
                     f"{m(rc):.1f} |" if rb and rc else
                     f"| {b} | {m(rb):.1f} | {m(rb, 'train_acc'):.1f} | – |" if rb else
                     f"| {b} | – | – | {m(rc):.1f} |")
    L.append("\n![curves](comm_curves.png)")
    (ROOT / "REPORT_comm.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["acc", "report"])
    ap.add_argument("--tasks", nargs="+", default=list(PREDICTED) + ["upos", "imdb"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    jobs = [(t, k, s, seed) for t, k, s in plan(a.tasks) for seed in a.seeds]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(run, *j): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)}] {futs[f]} -> {f.result()[1]}", flush=True)


if __name__ == "__main__":
    main()
