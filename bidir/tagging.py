"""Non-chained control: UPOS tagging from words only, same chunks, channel and rounds grid as
bidir/rounds.py. Predictions are fixed in PREREG_tagging.md (written before any run).

    python -m bidir.tagging train --threads 6
    python -m bidir.tagging report     # -> REPORT_tagging.md
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .channel import cfg_name, load, run
from .data import ROOT
from .rounds import OUT as ROUT, BUDGET, blk, full, masks, seed_ci

OUT = ROOT / "results" / "tagging"
TASK, LS, RS, SEEDS = "upos", [2, 4], [2, 4, 8], [0, 1, 2, 3, 4]


def plan(Ls=LS):
    C = [full()]
    for L in Ls:
        C += [blk(L, 0), blk(L, BUDGET)]
        for R in RS:
            C += [blk(L, BUDGET // R, R), blk(L, BUDGET, R, once=True), blk(L, 0, R)]
    return {cfg_name(c): c for c in C}


def zs(nm, root=OUT, task=TASK):
    d = root / task / nm
    return [np.load(d / f"seed{s}.npz") for s in SEEDS if (d / f"seed{s}.npz").exists()]


def errs(nm, mk_fn=None, root=OUT, task=TASK):
    """per-seed error % (optionally on a mask computed from the first seed's rows)"""
    out = []
    for z in zs(nm, root, task):
        ok = z["gold"] == z["pred"]
        mk = mk_fn(z) if mk_fn else np.ones(len(ok), bool)
        out.append(100 * (1 - ok[mk].mean()))
    return np.array(out)


def ambiguous_words():
    """word ids seen with more than one tag in training (plus UNK)"""
    tags = {}
    for w, p, _ in load(TASK)["train"]:
        for a, b in zip(w, p):
            tags.setdefault(a, set()).add(b)
    return np.array(sorted({1} | {a for a, t in tags.items() if len(t) > 1}))


def table(L, mk_fn, root, task, label):
    n = lambda R, kind: cfg_name({"msg": blk(L, BUDGET // R, R) if R > 1 else blk(L, BUDGET),
                                  "once": blk(L, BUDGET, R, once=True), "zero": blk(L, 0, R) if R > 1
                                  else blk(L, 0)}[kind])
    e = lambda nm: errs(nm, mk_fn, root, task)
    f, z1, m1 = e(cfg_name(full())), e(n(1, "zero")), e(n(1, "msg"))
    rows = [f"| {label} | full | 1 × 0 | 1 × 128 | " + " | ".join(
        f"R={R}: {R} × {BUDGET // R} / once / {R} × 0" for R in RS) + " |",
        "|---" * (4 + len(RS)) + "|"]
    cells = [f"{x.mean():.2f}" for x in (f, z1, m1)]
    stats = {"cost": seed_ci(z1, f), "msg": seed_ci(z1, m1), "n": len(f)}
    for R in RS:
        a, o, d = e(n(R, "msg")), e(n(R, "once")), e(n(R, "zero"))
        cells.append(f"{a.mean():.2f} / {o.mean():.2f} / {d.mean():.2f}")
        stats[R] = dict(inter=seed_ci(o, a), depth=seed_ci(z1, d),
                        ratio=(o.mean() - a.mean()) / max(z1.mean() - f.mean(), 1e-9))
    rows.append("| error % | " + " | ".join(cells) + " |")
    return rows, stats


def ratio_diff(L, R=4, n=10000):
    """head-selection minus tagging (interaction / chunking cost) at R, seed bootstrap"""
    rng = np.random.default_rng(0)
    S = {}
    for lab, root, task in [("tag", OUT, TASK), ("uas", ROUT, "uas")]:
        e = lambda c: errs(cfg_name(c), None, root, task)
        S[lab] = [e(full()), e(blk(L, 0)), e(blk(L, BUDGET, R, once=True)), e(blk(L, BUDGET // R, R))]

    def ratio(f, z1, o, a, boot=False):
        p = (lambda x: x[rng.integers(0, len(x), len(x))].mean()) if boot else (lambda x: x.mean())
        return (p(o) - p(a)) / (p(z1) - p(f))
    d = np.array([ratio(*S["uas"], True) - ratio(*S["tag"], True) for _ in range(n)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return ratio(*S["uas"]) - ratio(*S["tag"]), lo, hi, (d <= 0).mean()


def report():
    amb = ambiguous_words()
    L_ = ["# Non-chained control: part-of-speech tagging (pre-registered, PREREG_tagging.md)",
          "UPOS tagging from words only, UD English EWT, BiLSTM, same chunks, 128-bit channel and "
          "rounds grid as REPORT_rounds.md. Token error % on test, mean over seeds. "
          "Intervals: seed-level Welch 95% CIs. *Interaction* = error(R passes, 128 bits once) − "
          "error(R × 128/R): bits and passes matched, only the number of exchanges differs. "
          "*Ratio* = interaction / chunking cost (error(1 × 0) − error(full)). Head selection rows "
          "use the existing results/rounds runs (all arcs, same seeds and block sizes).", ""]
    summary = {}
    for L in LS:
        if not zs(cfg_name(blk(L, 0))):
            continue
        L_.append(f"\n## Blocks of {L}\n")
        for label, mk_fn, root, task in [
                ("tagging, all tokens", None, OUT, TASK),
                ("tagging, ambiguous words", lambda z: np.isin(z["word"], amb), OUT, TASK),
                ("head selection, all arcs", None, ROUT, "uas"),
                ("head selection, crossing arcs", lambda z: masks("uas", z, L)[0], ROUT, "uas")]:
            rows, st = table(L, mk_fn, root, task, label)
            summary[(L, label)] = st
            L_ += rows + ["", f"_{label}, {st['n']} seeds_: chunking cost {st['cost']}; "
                          f"message gain (1 × 0 − 1 × 128) {st['msg']}; " + "; ".join(
                              f"R = {R}: interaction {st[R]['inter']}, ratio {st[R]['ratio']:.2f}, "
                              f"depth {st[R]['depth']}" for R in RS), ""]
    L_ += ["\n## Predictions (from PREREG_tagging.md), checked\n"]
    for L in LS:
        t, u = summary.get((L, "tagging, all tokens")), summary.get((L, "head selection, all arcs"))
        if not t or not u:
            continue
        L_ += [f"- Blocks of {L}: (1) chunking cost {t['cost']}, message gain {t['msg']}; "
               f"(2) R = 4 interaction {t[4]['inter']} (prediction: CI includes 0); "
               f"(3) ratio {t[4]['ratio']:.2f} vs head selection {u[4]['ratio']:.2f} "
               f"(prediction: below {u[4]['ratio'] / 2:.2f})."]
    L_ += ["\n## Ratio difference (added after the first report, 2026-11-25)\n",
           "Prediction 3 compares point ratios. Seed bootstrap (10,000 resamples, seeds resampled "
           "separately per config) of head-selection ratio − tagging ratio at R = 4:"]
    for L in LS:
        if zs(cfg_name(blk(L, 0))):
            d, lo, hi, p = ratio_diff(L)
            L_.append(f"- Blocks of {L}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], share of resamples ≤ 0: {p:.3f}")
    (ROOT / "REPORT_tagging.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "report"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    load(TASK)
    P = plan()
    jobs = [(nm, s) for s in a.seeds for nm in P]
    f = lambda j: (j, run(TASK, j[0], j[1], out=OUT, cfg=P[j[0]])[1])
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
