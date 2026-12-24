"""Rounds or bandwidth? The same 128 bits per chunk sent in 1, 2, 4 or 8 rounds.

Blocks of L words (bidir/channel.py). A model with R passes runs R BiLSTMs in a row inside every
chunk; pass k > 1 reads the chunk again with what the chunk has received. Per chunk and per
sentence the bits are fixed at 128 sign bits:
  R x 128/R    after every pass, every chunk broadcasts a 128/R-bit message (R exchanges)
  R once       same R passes and the same 128 bits, all sent after pass 1 (one exchange)
  R x 0        same R passes, nothing crosses (equal computation, no communication)
Interaction = error(R once) - error(R x 128/R): bits and passes matched, only the number of
exchanges differs. Depth = error(1 x 0) - error(R x 0).

Transitions: on the frozen R-pass models, one decoder per pass (the joint decoder's size) is
trained on the features after that pass; per test arc, which errors pass k fixes or introduces.

    python -m bidir.rounds train --L 2 4 8 16 --threads 6
    python -m bidir.rounds trans --L 2 4 8 16 --threads 6
    python -m bidir.rounds train --treebank en_gum --L 2 4    # generalization
    python -m bidir.rounds train --task edge --L 2 4
    python -m bidir.rounds train --treebank de_gsd --L 2 4
    python -m bidir.rounds train --L 2 4 --seeds 3 4               # 5 seeds for the headline
    python -m bidir.rounds train --enc tf    # transformer: 8 layers, a message every 8/R layers
    python -m bidir.rounds report
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as Fn

from .channel import Parser, batches, cfg_name, chunk_ids_np, load, run
from .data import ROOT
from .diagnose import DECODERS, Decoder

OUT = ROOT / "results" / "rounds"
PT_OUT = ROOT / "results" / "pretrained"
BUDGET, RS, LS = 128, [1, 2, 4, 8], [2, 4, 8, 16]
N_BOOT = 2000


# transformer: 8 layers whatever R, so depth is built in; pt: pretrained RoBERTa (12 layers,
# bidir/pretrained.py), R in {1, 2, 4} so that a round is a whole number of layers
ENC = {"tf": dict(enc="tf", lr=5e-4), "pt": dict(enc="pt")}


def blk(L, d, R=1, once=False, enc=None):
    c = dict(kind="block", L=L, o=0, d=d, q=1, **ENC.get(enc, {}))
    return dict(c, R=R, once=True) if once else dict(c, R=R) if R > 1 else c


def full(enc=None):
    return dict(kind="full", **ENC.get(enc, {}))


def plan(Ls=LS, enc=None):
    C = [full(enc)]
    for L in Ls:
        C += [blk(L, 0, enc=enc), blk(L, BUDGET, enc=enc)]
        for R in [2, 4] if enc == "pt" else RS[1:]:
            C += [blk(L, BUDGET // R, R, enc=enc), blk(L, BUDGET, R, once=True, enc=enc)]
            C += [] if enc else [blk(L, 0, R)]
    return {cfg_name(c): c for c in C}


def names(L, R, enc=None):
    """messages, depth control (a transformer's is the 1 x 0 model), once"""
    return (cfg_name(blk(L, BUDGET // R, R, enc=enc)),
            cfg_name(blk(L, 0, 1 if enc else R, enc=enc)),
            cfg_name(blk(L, BUDGET, R, once=True, enc=enc)) if R > 1 else None)


def outdir(task, treebank, name=""):
    root = PT_OUT if name.startswith("pt_") else OUT
    return root / ("" if treebank == "en_ewt" else treebank) / task


# ---------------------------------------------------------------- per-pass decoders
def transitions(name, seed, epochs=60, patience=8):
    """Test predictions (R, N) of one decoder per pass on the frozen model."""
    path = OUT / "uas" / name / f"seed{seed}_rounds.npz"
    if path.exists():
        return "cached"
    torch.manual_seed(seed)
    c = plan()[name]
    d = load("uas")
    m = Parser(d["n_words"], d["n_upos"], c, "uas").cuda()
    m.load_state_dict(torch.load(OUT / "uas" / name / f"seed{seed}.pt"))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)

    def feats(b):
        with torch.no_grad():
            m.features(b["W"], b["P"], b["n"])
            wh = m.where(m._cid.clamp(max=63))
            return [torch.cat([h, wh] + ([ctx] if ctx is not None else []), -1)
                    for h, ctx in m._rounds]

    b0 = next(batches(d, "dev", "uas", 2))
    decs = [Decoder(f.size(-1), **DECODERS["same"]).cuda() for f in feats(b0)]
    opt = torch.optim.AdamW([p for dec in decs for p in dec.parameters()], lr=1e-3)

    def predict(split):
        out, cor, tot = [[] for _ in decs], np.zeros(len(decs)), 0
        with torch.no_grad():
            for b in batches(d, split, "uas", 256):
                T = b["W"].size(1)
                valid = torch.arange(T, device="cuda")[None] < b["n"][:, None]
                mk = b["Y"] != -100
                tot += mk.sum().item()
                for k, (dec, f) in enumerate(zip(decs, feats(b))):
                    p = dec.score(f, b["n"]).argmax(-1)
                    cor[k] += ((p == b["Y"]) & mk).sum().item()
                    out[k].append(torch.where(p == T, -1, p)[valid].cpu().numpy())
        return [np.concatenate(o) for o in out], cor / tot

    rng, best = random.Random(seed), (-1.0, None, -1)
    for ep in range(epochs):
        for dec in decs:
            dec.train()
        for b in batches(d, "train", "uas", 32, rng):
            loss = sum(Fn.cross_entropy(dec.score(f, b["n"]).flatten(0, 1), b["Y"].flatten())
                       for dec, f in zip(decs, feats(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
        for dec in decs:
            dec.eval()
        a = predict("dev")[1].mean()  # the decoders train together; stop on their mean
        if a > best[0]:
            best = (a, [{k: v.clone() for k, v in dec.state_dict().items()} for dec in decs], ep)
        if ep - best[2] >= patience:
            break
    for dec, sd in zip(decs, best[1]):
        dec.load_state_dict(sd)
    pred, _ = predict("test")
    dev = predict("dev")[1]
    np.savez_compressed(path, pred=np.stack(pred))
    path.with_suffix(".json").write_text(json.dumps(dict(dev_acc=dev.tolist(), best_epoch=best[2])))
    return "dev " + " ".join(f"{a:.4f}" for a in dev)


# ---------------------------------------------------------------- report
def items(task, treebank, name):
    """Seed-averaged correctness per test item, the item arrays, number of seeds."""
    fs = sorted(outdir(task, treebank, name).joinpath(name).glob("seed?.npz"))
    if not fs:
        return None, None, 0
    zs = [np.load(f) for f in fs]
    if task == "edge":
        oks = [(z["prob"] > 0.5) == (z["y"] > 0.5) for z in zs]
    else:
        oks = [z["gold"] == z["pred"] for z in zs]
    return np.mean(oks, 0), zs[0], len(fs)


def seed_errs(task, treebank, name, mk):
    """Error % on mask mk for every seed separately."""
    fs = sorted(outdir(task, treebank, name).joinpath(name).glob("seed?.npz"))
    out = []
    for f in fs:
        z = np.load(f)
        ok = (z["prob"] > 0.5) == (z["y"] > 0.5) if task == "edge" else z["gold"] == z["pred"]
        out.append(100 * (1 - ok[mk].mean()))
    return np.array(out)


def seed_ci(a, b):
    """Mean of a − b over independently trained seeds, Welch 95% t-interval (CIs from seed
    variation, unlike the sentence bootstrap)."""
    from scipy import stats
    if len(a) < 2 or len(b) < 2:
        return "–"
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    h = stats.t.ppf(0.975, df) * se
    return f"{d:+.1f} [{d - h:+.1f}, {d + h:+.1f}]"


def masks(task, z, L):
    cfg = blk(L, 0)
    if task == "edge":
        keep = np.ones(len(z["i"]), bool)
        a, b = z["i"], z["j"]
    else:
        keep = z["gold"] >= 0  # non-ROOT arcs
        a, b = z["dep"], np.maximum(z["gold"], 0)
    cross = keep & (chunk_ids_np(cfg, a, z["n"]) != chunk_ids_np(cfg, b, z["n"]))
    return cross, keep & ~cross


class Boot:
    """Sentence bootstrap of mean differences, fixed resamples per mask."""

    def __init__(self, sid, rng):
        self.u, self.inv = np.unique(sid, return_inverse=True)
        self.W = np.stack([np.bincount(rng.integers(0, len(self.u), len(self.u)),
                                       minlength=len(self.u)) for _ in range(N_BOOT)])

    def __call__(self, x, mk):
        s = np.bincount(self.inv[mk], x[mk], len(self.u))
        n = np.bincount(self.inv[mk], minlength=len(self.u))
        bs = (self.W @ s) / (self.W @ n)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f"{100 * x[mk].mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def err(ok, mk):
    return "–" if ok is None else f"{100 * (1 - ok[mk].mean()):.1f}"


def bits_table(task, treebank, L_, rng, enc=None):
    okF, z, nF = items(task, treebank, cfg_name(full(enc)))
    if okF is None:
        return
    tf = enc is not None  # equal depth by construction
    boot = Boot(z["sid"], rng)
    unit = "pairs" if task == "edge" else "arcs"
    summary = {}
    for L in LS:
        n_seeds = items(task, treebank, names(L, 1, enc)[0])[2]
        if not n_seeds:
            continue
        cross, within = masks(task, z, L)
        allm = cross | within
        L_ += [f"\n#### Blocks of {L}: {cross.sum()} crossing, {within.sum()} within-chunk "
               f"{unit}, {n_seeds} seeds\n",
               f"| passes | {unit} | R × 128/R bits | R passes, 128 bits once | R × 0 bits | "
               "full | interaction: once − R×128/R | interaction, seed-level | "
               "depth: 1×0 − R×0 | 1×128 − R×128/R |",
               "|---" * 10 + "|"]
        ok10 = items(task, treebank, names(L, 1, enc)[1])[0]
        ok1m = items(task, treebank, names(L, 1, enc)[0])[0]
        for R in RS:
            nm, nd, no = names(L, R, enc)
            okM, okD = items(task, treebank, nm)[0], items(task, treebank, nd)[0]
            okO = items(task, treebank, no)[0] if no else None
            if okM is None and (okD is None or tf):
                continue
            if okM is not None:
                summary.setdefault(L, {})[R] = (okM, cross, allm)
            for lab, mk in (("crossing", cross), ("within", within)):
                d = lambda a, b: "–" if a is None or b is None else boot(b - a, mk)
                sc = (seed_ci(seed_errs(task, treebank, no, mk), seed_errs(task, treebank, nm, mk))
                      if R > 1 and okO is not None and okM is not None else "–")
                L_.append(f"| {R} | {lab} | {err(okM, mk)} | {err(okO, mk)} | {err(okD, mk)} | "
                          f"{err(okF, mk)} | {d(okO, okM) if R > 1 else '–'} | {sc} | "
                          f"{d(ok10, okD) if R > 1 and not tf else '–'} | "
                          f"{d(ok1m, okM) if R > 1 else '–'} |")
    if summary:
        L_ += ["\n#### Chunk-size sweep: error % on crossing " + unit + " (all " + unit +
               " in brackets), 128 bits per chunk\n",
               "| blocks of | " + " | ".join(f"{R} × {BUDGET // R}" for R in RS) +
               " | full model |", "|---" * (len(RS) + 2) + "|"]
        for L, row in summary.items():
            cross, allm = next(iter(row.values()))[1:]
            cell = lambda R: (f"{err(row[R][0], cross)} ({err(row[R][0], allm)})"
                              if R in row else "–")
            L_.append(f"| {L} | " + " | ".join(cell(R) for R in RS) +
                      f" | {err(okF, cross)} ({err(okF, allm)}) |")
    L_.append(f"\n_Seeds: {nF} (full model)._" + (
        f" {'8' if enc == 'tf' else '12'} layers in every model, so *R × 0* is the 1 × 0 model "
        "and the depth effect is zero by construction." if tf else ""))


def per_pass(name):
    """Seed-averaged correctness per pass (R, N) from the per-pass decoders."""
    fs = sorted((OUT / "uas" / name).glob("seed?_rounds.npz"))
    if not fs:
        return None
    gold = np.load(OUT / "uas" / name / "seed0.npz")["gold"]
    return np.mean([np.load(f)["pred"] == gold for f in fs], 0)


def trans_section(L_, rng):
    okF, z, _ = items("uas", "en_ewt", "full")
    boot = Boot(z["sid"], rng)
    L_ += ["\n## 2. Which errors does each round fix or introduce?\n",
           "One decoder per pass, trained on the frozen model's features after that pass (head "
           "selection, EWT). For crossing arcs: *fixed* = wrong after pass k−1 and right after "
           "pass k, *broken* = the reverse, as % of crossing arcs (seed-averaged per arc); "
           "*net* with a 95% sentence-bootstrap CI. *Depth control net*: the same pass of the "
           "R × 0 model (no communication).\n"]
    for L in LS:
        rows = []
        for R in RS[1:]:
            okM, okD = per_pass(names(L, R)[0]), per_pass(names(L, R)[1])
            if okM is None:
                continue
            cross, _ = masks("uas", z, L)
            rows.append(f"| {R} | 1 | {err(okM[0], cross)} | – | – | – | – |")
            for k in range(1, len(okM)):
                a, b = okM[k - 1], okM[k]
                fx = 100 * ((1 - a) * b)[cross].mean()  # seed-averaged per arc: E[!a b]
                br = 100 * (a * (1 - b))[cross].mean()
                dn = "–" if okD is None else boot(okD[k] - okD[k - 1], cross)
                rows.append(f"| {R} | {k + 1} | {err(b, cross)} | {fx:.1f} | {br:.1f} | "
                            f"{boot(b - a, cross)} | {dn} |")
        if rows:
            L_ += [f"\n### Blocks of {L}\n",
                   "| R | after pass | crossing error | fixed | broken | net | depth control net |",
                   "|---|---|---|---|---|---|---|"] + rows
    L_ += ["\n### What the later rounds fix: crossing arcs by type, R = 8 (pass 1 → pass 8)\n",
           "*Chunk distance*: how many chunks apart dependent and head are. Net = error after "
           "pass 1 − error after pass 8 (CI); the depth control is the R = 8 model without "
           "messages.\n",
           "| blocks of | arcs | n | error pass 1 | error pass 8 | net, messages | "
           "net, depth control |", "|---" * 7 + "|"]
    for L in LS:
        okM, okD = per_pass(names(L, 8)[0]), per_pass(names(L, 8)[1])
        if okM is None:
            continue
        cross, _ = masks("uas", z, L)
        cfg = blk(L, 0)
        cd = np.abs(chunk_ids_np(cfg, z["dep"], z["n"]) -
                    chunk_ids_np(cfg, np.maximum(z["gold"], 0), z["n"]))
        ln = np.abs(z["dep"] - z["gold"])
        groups = [("chunk distance 1", cross & (cd == 1)), ("chunk distance ≥ 2", cross & (cd >= 2)),
                  ("length ≤ 2", cross & (ln <= 2)), ("length 3–5", cross & (ln >= 3) & (ln <= 5)),
                  ("length ≥ 6", cross & (ln >= 6))]
        for lab, mk in groups:
            if mk.sum() < 30:
                continue
            dn = "–" if okD is None else boot(okD[-1] - okD[0], mk)
            L_.append(f"| {L} | {lab} | {mk.sum()} | {err(okM[0], mk)} | {err(okM[-1], mk)} | "
                      f"{boot(okM[-1] - okM[0], mk)} | {dn} |")


def report():
    rng = np.random.default_rng(0)
    L_ = ["# Rounds or bandwidth? 128 bits per chunk in 1, 2, 4 or 8 rounds",
          "_Generated by `python -m bidir.rounds report`; do not edit by hand._\n",
          "Blocks of L words; every chunk sends 128 sign bits in total. *R × 128/R*: a message "
          "after each of R passes. *R passes, 128 bits once*: same passes and bits, one exchange. "
          "*R × 0*: same passes, no communication (equal computation). Error % on test items, "
          "seed-averaged per item (seeds per table); effects are differences of error % (positive = the "
          "second model is better) with 95% sentence-bootstrap CIs; the *seed-level* interaction is the "
          "difference of per-seed error means with a Welch 95% t-interval over seeds, which "
          "includes training variation. *Crossing* = the two words "
          "are in different chunks. Code: `bidir/rounds.py`, model `bidir/channel.py`.\n"]
    L_.append("\n## 1. Head selection, UD English EWT\n")
    bits_table("uas", "en_ewt", L_, rng)
    trans_section(L_, rng)
    L_ += ["\n## 3. Transformer encoder, head selection, UD English EWT\n",
           "8 pre-norm layers (256-d, 4 heads), attention only inside the chunk, trained from "
           "scratch (lr 5e-4). R rounds = a message exchange after every 8/R layers; what "
           "arrives is added to the residual stream. *Once*: all 128 bits after the first 8/R "
           "layers.\n"]
    bits_table("uas", "en_ewt", L_, rng, "tf")
    L_ += ["\n## 4. Pretrained encoder, head selection\n",
           "RoBERTa-base (XLM-RoBERTa-base for German) fine-tuned with attention only inside the "
           "chunk (`bidir/pretrained.py`; lr 2e-5, head 1e-3, at most 15 epochs). R rounds = a "
           "message exchange after every 12/R layers, added to the residual stream; R = 8 does "
           "not divide 12 layers and is not run.\n"]
    for tb, title in (("en_ewt", "UD English EWT"), ("de_gsd", "UD German GSD")):
        if items("uas", tb, cfg_name(full("pt")))[0] is not None:
            L_.append(f"\n### {title}\n")
            bits_table("uas", tb, L_, rng, "pt")
    L_.append("\n## 5. Generalization (BiLSTM)\n")
    for task, tb, title in (("uas", "en_gum", "Head selection, UD English GUM"),
                            ("uas", "de_gsd", "Head selection, UD German GSD"),
                            ("edge", "en_ewt", "Edge existence (hard negatives), UD English EWT")):
        if items(task, tb, "full")[0] is not None:
            L_.append(f"\n### {title}\n")
            bits_table(task, tb, L_, rng)
    (ROOT / "REPORT_rounds.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "trans", "report"])
    ap.add_argument("--task", default="uas", choices=["uas", "edge"])
    ap.add_argument("--treebank", default="en_ewt")
    ap.add_argument("--enc", choices=["tf"], help="transformer instead of BiLSTM")
    ap.add_argument("--L", nargs="+", type=int, default=LS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    load(a.task, a.treebank)
    P = plan(a.L, a.enc)
    if a.stage == "train":
        save = a.task == "uas" and a.treebank == "en_ewt" and not a.enc  # for the transitions
        jobs = [(nm, s) for s in a.seeds for nm in P]  # every config at seed 0 first
        f = lambda j: (j, run(a.task, j[0], j[1], out=OUT, cfg=P[j[0]], save=save and
                              P[j[0]].get("R", 1) > 1 and not P[j[0]].get("once"),
                              treebank=a.treebank)[1])
    else:
        jobs = [(nm, s) for s in a.seeds for nm, c in P.items()
                if c.get("R", 1) > 1 and not c.get("once")]
        f = lambda j: (j, transitions(*j))
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
