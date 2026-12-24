"""Why does a chunked encoder miss a crossing arc? Capacity, selection, or use.

Head selection (UAS, UD EWT), blocks of L words, every chunk broadcasts b sign bits
(bidir/channel.py). For the arcs whose two words lie in different chunks:

  E0  error of the jointly trained model (base)
  E1  same frozen encoder and messages, a new stronger decoder trained on top
      (3-layer 512-unit MLPs + 512-d biaffine)                     use       = E0 − E1
  E2  supervised-selection model: same b bits, the sender is also trained to say which of its
      words have an arc to an earlier / later chunk; stronger decoder     selection = E1 − E2
  E3  high-capacity channel: every word reads the other chunks with a float query and a float
      reply (64 numbers each); stronger decoder                           capacity  = E2 − E3
  E4  full BiLSTM (no boundary); stronger decoder                         one round = E3 − E4

Controls: the same decoder size retrained on frozen features (the retraining effect alone), and
the same steps on within-chunk arcs. A message probe asks directly whether the frozen bits tell
which of the sender's words link outside the chunk, against the sender's own pre-message summary.

    python -m bidir.diagnose train --threads 4
    python -m bidir.diagnose probe --threads 4
    python -m bidir.diagnose report
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Parser, batches, cfg_name, chunk_ids_np, load, outside_targets, run
from .data import ROOT

OUT = ROOT / "results" / "diagnose"
LS, BS = [2, 4], [1, 4, 16, 64]
N_BOOT = 2000


def plan():
    blk = lambda L, d, q, **kw: dict(kind="block", L=L, o=0, d=d, q=q, **kw)
    C = [dict(kind="full")]
    for L in LS:
        C += [blk(L, b, 1) for b in [0] + BS] + [blk(L, b, 1, sup=True) for b in BS]
        C += [blk(L, 0, 1, policy="all", rate=1.0, qb=0, rb=0)]
        C += [blk(L, b, 1, reread=True) for b in (0, 16, 64)]  # two rounds (see ROUNDS)
        C += [blk(L, b, 1, reread=True, rounds=2) for b in (16, 64)]
    return {cfg_name(c): c for c in C}


def cap_name(L):
    return f"L{L}o0_d0q1_all1.0_qb0rb0"


# ---------------------------------------------------------------- decoders on frozen features
class Decoder(nn.Module):
    def __init__(self, dim, arc, layers):
        super().__init__()
        def mlp():
            mods, d = [], dim
            for _ in range(layers):
                mods += [nn.Linear(d, arc), nn.ReLU(), nn.Dropout(0.2)]
                d = arc
            return nn.Sequential(*mods)
        self.dep, self.head = mlp(), mlp()
        self.root = nn.Parameter(torch.zeros(arc))
        self.U = nn.Parameter(torch.zeros(arc, arc))
        self.u = nn.Linear(arc, 1, bias=False)

    score = Parser.score


DECODERS = {"same": dict(arc=256, layers=1), "strong": dict(arc=512, layers=3)}


def load_model(name, seed):
    c = plan()[name]
    d = load("uas")
    m = Parser(d["n_words"], d["n_upos"], c, "uas").cuda()
    m.load_state_dict(torch.load(OUT / "uas" / name / f"seed{seed}.pt"))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, d


def redecode(name, seed, kind, epochs=60, patience=8):
    path = OUT / "uas" / name / f"seed{seed}_{kind}.npz"
    if path.exists():
        return "cached"
    torch.manual_seed(seed)
    m, d = load_model(name, seed)
    b0 = next(batches(d, "dev", "uas", 2))
    with torch.no_grad():
        dim = m.features(b0["W"], b0["P"], b0["n"]).size(-1)
    dec = Decoder(dim, **DECODERS[kind]).cuda()
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3)
    rng, best = random.Random(seed), (-1.0, None, -1)

    def acc(split):
        dec.eval()
        c = t = 0
        with torch.no_grad():
            for b in batches(d, split, "uas", 256):
                S = dec.score(m.features(b["W"], b["P"], b["n"]), b["n"])
                mk = b["Y"] != -100
                c += ((S.argmax(-1) == b["Y"]) & mk).sum().item()
                t += mk.sum().item()
        return c / t

    for ep in range(epochs):
        dec.train()
        for b in batches(d, "train", "uas", 32, rng):
            with torch.no_grad():
                h = m.features(b["W"], b["P"], b["n"])
            loss = Fn.cross_entropy(dec.score(h, b["n"]).flatten(0, 1), b["Y"].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = acc("dev")
        if a > best[0]:
            best = (a, {k: v.clone() for k, v in dec.state_dict().items()}, ep)
        if ep - best[2] >= patience:
            break
    dec.load_state_dict(best[1])
    dec.eval()
    pred = []
    with torch.no_grad():  # same item order as channel.detail: batches of 256, valid words
        for b in batches(d, "test", "uas", 256):
            S = dec.score(m.features(b["W"], b["P"], b["n"]), b["n"])
            T = b["W"].size(1)
            valid = torch.arange(T, device="cuda")[None] < b["n"][:, None]
            p = S.argmax(-1)[valid]
            pred.append(torch.where(p == T, -1, p).cpu().numpy())
    np.savez_compressed(path, pred=np.concatenate(pred))
    path.with_suffix(".json").write_text(json.dumps(dict(dev_acc=best[0], best_epoch=best[2])))
    return f"dev {best[0]:.4f}"


def msg_probe(name, seed, epochs=30, patience=5):
    """Can a probe read 'which of my words link left / right' from the frozen message (and from
    the sender's pre-message summary)? Test accuracy and F1 of the positive class."""
    path = OUT / "uas" / name / f"seed{seed}_probe.json"
    if path.exists():
        return "cached"
    torch.manual_seed(seed)
    m, d = load_model(name, seed)
    c = m.c
    res = {}
    for src in ("msg", "summ"):
        din = c["d"] if src == "msg" else m._modules["lstm"].hidden_size * 2
        pr = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Linear(256, 2 * c["L"])).cuda()
        opt = torch.optim.AdamW(pr.parameters(), lr=1e-3)

        def data(split, rng=None, bs=64):
            for b in batches(d, split, "uas", bs, rng):
                with torch.no_grad():
                    m.features(b["W"], b["P"], b["n"])
                    x = m._msg if src == "msg" else m._summ
                    tgt, ok = outside_targets(b["Y"], b["n"], m._cid, x.size(1), c)
                yield x, tgt, ok

        def evaluate(split):
            tp = fp = fn = cor = tot = 0
            with torch.no_grad():
                for x, tgt, ok in data(split, bs=256):
                    p = (pr(x).view(*tgt.shape) > 0).float()[ok]
                    y = tgt[ok]
                    tp += (p * y).sum().item()
                    fp += (p * (1 - y)).sum().item()
                    fn += ((1 - p) * y).sum().item()
                    cor += (p == y).sum().item()
                    tot += y.numel()
            return cor / tot, 2 * tp / max(2 * tp + fp + fn, 1)

        rng, best = random.Random(seed), (-1.0, None, -1)
        for ep in range(epochs):
            for x, tgt, ok in data("train", rng):
                loss = Fn.binary_cross_entropy_with_logits(pr(x).view(*tgt.shape)[ok], tgt[ok])
                opt.zero_grad()
                loss.backward()
                opt.step()
            f1 = evaluate("dev")[1]
            if f1 > best[0]:
                best = (f1, {k: v.clone() for k, v in pr.state_dict().items()}, ep)
            if ep - best[2] >= patience:
                break
        pr.load_state_dict(best[1])
        res[src] = dict(zip(("acc", "f1"), evaluate("test")))
    pos = []
    for x, tgt, ok in data("test", bs=256):
        pos.append(tgt[ok].mean().item())
    res["positive_rate"] = float(np.mean(pos))
    path.write_text(json.dumps(res))
    return f"msg f1 {res['msg']['f1']:.3f} summ f1 {res['summ']['f1']:.3f}"


# ---------------------------------------------------------------- report
def per_arc(name, kind):
    """Seed-averaged correctness of every test word (None if missing) and the base arrays."""
    fs = sorted((OUT / "uas" / name).glob("seed?.npz"))
    if not fs:
        return None, None
    base = np.load(fs[0])
    oks = []
    for f in fs:
        z = np.load(f)
        if kind == "joint":
            oks.append(z["gold"] == z["pred"])
        else:
            g = f.with_name(f.stem + f"_{kind}.npz")
            if not g.exists():
                return None, None
            oks.append(z["gold"] == np.load(g)["pred"])
    return np.mean(oks, 0), base


def report():
    C = plan()
    rng = np.random.default_rng(0)
    L_ = ["# Why does a chunked encoder miss a crossing arc?",
          "_Generated by `python -m bidir.diagnose report`; do not edit by hand._\n",
          "Head selection (UD EWT), blocks of L words, b sign bits per chunk message. Error % on "
          "test arcs (non-ROOT), seed-averaged per arc (3 seeds). Components are differences of "
          "error rates, with 95% sentence-bootstrap CIs (see `bidir/diagnose.py`). *Crossing* = "
          "the dependent and its head are in different chunks.\n"]
    for L in LS:
        L_ += [f"\n## Blocks of {L}\n"]
        okF, zF = per_arc("full", "strong")
        okF0, _ = per_arc("full", "joint")
        okC, _ = per_arc(cap_name(L), "strong")
        cfg = C[f"L{L}o0_d0q1"]
        z = zF
        keep = z["gold"] >= 0
        cross = keep & (chunk_ids_np(cfg, z["dep"], z["n"]) !=
                        chunk_ids_np(cfg, np.maximum(z["gold"], 0), z["n"]))
        within = keep & ~cross
        sid = z["sid"]
        L_ += [f"{cross.sum()} crossing arcs, {within.sum()} within-chunk arcs. Capacity "
               f"reference: float requests ({cap_name(L)}); E4 = full BiLSTM + stronger decoder "
               f"(joint full BiLSTM: crossing {100 * (1 - okF0[cross].mean()):.1f}%).\n",
               "| bits | arcs | E0 joint | E0' same-size re-decode | E1 strong re-decode | "
               "E2 supervised selection | E3 capacity | E4 full | use E0−E1 | selection E1−E2 | "
               "capacity E2−E3 | one round E3−E4 |", "|---" * 13 + "|"]
        for b in [0] + BS:
            base = f"L{L}o0_d{b}q1"
            ok0, _ = per_arc(base, "joint")
            ok0s, _ = per_arc(base, "same")
            ok1, _ = per_arc(base, "strong")
            ok2, _ = per_arc(f"{base}_sup", "strong") if b else (None, None)
            if ok0 is None or ok1 is None:
                continue
            for lab, mk in (("crossing", cross), ("within", within)):
                E = lambda ok: None if ok is None else 100 * (1 - ok[mk].mean())
                es = [E(ok0), E(ok0s), E(ok1), E(ok2), E(okC), E(okF)]
                cell = lambda e: "–" if e is None else f"{e:.1f}"

                def comp(a, b_):
                    if a is None or b_ is None:
                        return "–"
                    u, inv = np.unique(sid[mk], return_inverse=True)
                    da = (1 - a[mk]) - (1 - b_[mk])
                    bs = []
                    for _ in range(N_BOOT):
                        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
                        bs.append((da * w).sum() / w.sum())
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    return f"{100 * da.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                L_.append(f"| {b} | {lab} | " + " | ".join(cell(e) for e in es) + " | " +
                          " | ".join([comp(ok0, ok1), comp(ok1, ok2), comp(ok2, okC),
                                      comp(okC, okF)]) + " |")
        L_ += [f"\n### Message probe, blocks of {L}\n",
               "Can a probe (MLP) read from the frozen message which of the sender's words have "
               "an arc to an earlier / later chunk? *Summary* = the same probe on the sender's "
               "256-d chunk summary before the message (what it could have sent). F1 of the "
               "positive class, mean over seeds.\n",
               "| bits | message (base) | message (supervised) | summary (base) | positive rate |",
               "|---|---|---|---|---|"]
        for b in BS:
            row = []
            pos = None
            for nm, src in ((f"L{L}o0_d{b}q1", "msg"), (f"L{L}o0_d{b}q1_sup", "msg"),
                            (f"L{L}o0_d{b}q1", "summ")):
                fs = sorted((OUT / "uas" / nm).glob("seed?_probe.json"))
                if not fs:
                    row.append("–")
                    continue
                rs = [json.loads(f.read_text()) for f in fs]
                row.append(f"{np.mean([r[src]['f1'] for r in rs]):.3f}")
                pos = np.mean([r["positive_rate"] for r in rs])
            L_.append(f"| {b} | " + " | ".join(row) + f" | {'–' if pos is None else f'{pos:.3f}'} |")
    rounds_section(C, L_, rng)
    (ROOT / "REPORT_diagnose.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def rounds_section(C, L_, rng):
    """Is the residual a one-round limit? Joint models only (no re-decoding)."""
    L_ += ["\n## Two rounds: re-reading the chunk after the messages arrive\n",
           "*reread*: a second BiLSTM re-reads each chunk with the received context as input "
           "(same messages, same bits). *2 messages*: after re-reading, every chunk sends a second "
           "b-bit message (2× the bits). *Depth control*: the same second BiLSTM with no message. "
           "Jointly trained models, error % on test arcs; effects with 95% sentence-bootstrap CIs. "
           "*Gap closed* = share of the base model's crossing-arc gap to the full BiLSTM that the "
           "re-read removes.\n"]
    okF, z = per_arc("full", "joint")
    for L in LS:
        cfg = C[f"L{L}o0_d0q1"]
        keep = z["gold"] >= 0
        cross = keep & (chunk_ids_np(cfg, z["dep"], z["n"]) !=
                        chunk_ids_np(cfg, np.maximum(z["gold"], 0), z["n"]))
        within, sid = keep & ~cross, z["sid"]
        okC, _ = per_arc(cap_name(L), "joint")

        def diff(a, b, mk):
            u, inv = np.unique(sid[mk], return_inverse=True)
            da = b[mk] - a[mk]  # ok(b) − ok(a) = error(a) − error(b)
            bs = []
            for _ in range(N_BOOT):
                w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
                bs.append((da * w).sum() / w.sum())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            return f"{100 * da.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"

        L_ += [f"\n### Blocks of {L}\n",
               "| bits | arcs | one round | reread | 2 messages | float requests | full BiLSTM | "
               "one round − reread | reread − 2 messages | gap closed by reread |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for b in (0, 16, 64):
            ok1, _ = per_arc(f"L{L}o0_d{b}q1", "joint")
            okR, _ = per_arc(f"L{L}o0_d{b}q1_reread", "joint")
            ok2, _ = per_arc(f"L{L}o0_d{b}q1_r2", "joint") if b else (None, None)
            if ok1 is None or okR is None:
                continue
            for lab, mk in (("crossing", cross), ("within", within)):
                E = lambda ok: "–" if ok is None else f"{100 * (1 - ok[mk].mean()):.1f}"
                e1, eR, eF = (100 * (1 - o[mk].mean()) for o in (ok1, okR, okF))
                closed = f"{100 * (e1 - eR) / (e1 - eF):.0f}%" if e1 > eF else "–"
                L_.append(f"| {b}{' (depth control)' if b == 0 else ''} | {lab} | {E(ok1)} | "
                          f"{E(okR)} | {E(ok2)} | {E(okC)} | {E(okF)} | {diff(ok1, okR, mk)} | "
                          f"{'–' if ok2 is None else diff(okR, ok2, mk)} | {closed} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "probe", "report"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    load("uas")
    P = plan()
    if a.stage == "train":
        jobs = [(nm, s) for nm in P for s in a.seeds]
        f = lambda j: (j, run("uas", j[0], j[1], out=OUT, cfg=P[j[0]], save=True)[1])
    else:
        jobs = [(nm, s, k) for nm in P for s in a.seeds for k in ("same", "strong")]
        jobs += [(nm, s, "probe") for nm, c in P.items() if c.get("d") for s in a.seeds]
        f = lambda j: (j, msg_probe(j[0], j[1]) if j[2] == "probe" else redecode(*j))
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
