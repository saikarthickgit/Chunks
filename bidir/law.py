"""Bits-per-round law: does the best number of rounds scale with the budget?

At 128 bits per chunk, 4 x 32 is best at every block size (REPORT_rounds.md), each 32-bit round
carries about 25-29 bits (REPORT_p0.md, entropy), and with float messages 4 x 32 = 4 x 128.
Hypothesis written before running (2026-11-17): a fixed useful width b* of about 32 bits per round,
so the best R is about B / 32: R = 2 at B = 64, 4 at B = 128, 8 at B = 256. Alternative: the
best R stays at 4 whatever the budget (depth or optimisation, not width).

BiLSTM, head selection, EWT, blocks of 2 and 4, R in {1, 2, 4, 8, 16} at B in {64, 256};
B = 128 and the R x 0 controls for R <= 8 are reused from bidir/rounds.py (seeds 0-2 only, so
every budget has the same seeds); R = 16 x 0 is new.

    python -m bidir.law train --threads 6
    python -m bidir.law train --treebank de_gsd --R 1 2 4 8    # replication, German GSD
    python -m bidir.law train --enc tf --L 2 --R 1 2 4 8      # replication, transformer
    python -m bidir.law report        # -> REPORT_law.md (every setting that has runs)

Replications (added 2026-11-18, after the EWT result rejected B / 32): same budgets, R <= 8.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .channel import cfg_name, load, run
from .data import ROOT
from .rounds import OUT as ROUT, Boot, blk, masks, seed_ci

OUT = ROOT / "results" / "law"
BUDGETS, RS, LS, SEEDS = [64, 128, 256], [1, 2, 4, 8, 16], [2, 4], [0, 1, 2]


def cfg(L, B, R, enc=None):
    return blk(L, B // R, R, enc=enc)


def plan(Ls=LS, Rs=RS, enc=None):
    """New configs only: B = 64 and 256 at every R, R = 16 at B = 128, and 16 x 0
    (the R x 0 depth controls only for the BiLSTM; the transformer keeps 8 layers)."""
    P = {}
    for L in Ls:
        for B in BUDGETS:
            for R in Rs:
                if B == 128 and R <= 8:
                    continue  # exists in results/rounds
                c = cfg(L, B, R, enc)
                P[cfg_name(c)] = c
        if 16 in Rs and not enc:
            c = blk(L, 0, 16)
            P[cfg_name(c)] = c
    return P


def sub(tb):
    return "" if tb == "en_ewt" else tb


def where(nm, tb="en_ewt"):
    """results dir holding a config: new ones here, the rest in results/rounds."""
    d = OUT / sub(tb) / "uas" / nm
    return d if d.exists() else ROUT / sub(tb) / "uas" / nm


def seeds_of(nm, tb="en_ewt"):
    d = where(nm, tb)
    return [np.load(d / f"seed{s}.npz") for s in SEEDS if (d / f"seed{s}.npz").exists()]


SETTINGS = [("en_ewt", None, "BiLSTM, UD English EWT"), ("de_gsd", None, "BiLSTM, UD German GSD"),
            ("en_ewt", "tf", "Transformer (8 layers), UD English EWT")]


def report():
    rng = np.random.default_rng(0)
    L_ = ["# Bits-per-round law: best number of rounds against the budget",
          "BiLSTM, head selection, UD English EWT, seeds 0–2. Every chunk sends B sign bits in total, "
          "B/R after each of R passes. Error % on crossing arcs (all arcs in brackets), seed-averaged "
          "per arc. *Best R* = lowest crossing error; the next columns compare it with its "
          "neighbours (positive = best R is better), seed-level Welch 95% CIs over the 3 seeds.",
          "",
          "Hypothesis before running: best R ≈ B / 32 (2, 4, 8 for B = 64, 128, 256). "
          "Alternative: best R = 4 at every budget. The EWT BiLSTM rows were the test; German "
          "and the transformer were added afterwards as replications."]
    for tb, enc, title in SETTINGS:
      for L in LS:
        if not seeds_of(cfg_name(cfg(L, 64, 1, enc)), tb):
            continue
        z0 = seeds_of(cfg_name(cfg(L, 128, 1, enc)), tb)[0]
        cross, within = masks("uas", z0, L)
        boot = Boot(z0["sid"], rng)
        L_ += [f"\n## {title}, blocks of {L} ({cross.sum()} crossing arcs)\n",
               "| budget B | " + " | ".join(f"R = {R}" for R in RS) + " | best R | best vs R/2 | best vs 2R |",
               "|---" * (len(RS) + 4) + "|"]
        best_by_B = {}
        for B in BUDGETS:
            cells, errs, per = [], {}, {}
            for R in RS:
                zs = seeds_of(cfg_name(cfg(L, B, R, enc)), tb)
                if len(zs) < len(SEEDS):
                    cells.append(f"– ({len(zs)} seeds)")
                    continue
                ok = np.mean([z["gold"] == z["pred"] for z in zs], 0)
                e, ea = 100 * (1 - ok[cross].mean()), 100 * (1 - ok[cross | within].mean())
                errs[R] = e
                per[R] = np.array([100 * (1 - (z["gold"] == z["pred"])[cross].mean()) for z in zs])
                cells.append(f"{e:.1f} ({ea:.1f})")
            if not errs:
                continue
            b = min(errs, key=errs.get)
            best_by_B[B] = b
            nb = lambda r: seed_ci(per[r], per[b]) if r in per else "–"
            L_.append(f"| {B} | " + " | ".join(cells) + f" | {b} | {nb(b // 2)} | {nb(b * 2)} |")
        # depth-only controls at equal passes
        if not enc:
          L_ += ["\n_Depth only (R × 0, same passes, no messages), crossing error:_ " +
               ", ".join(f"R = {R}: " + (f"{100 * (1 - np.mean([z['gold'] == z['pred'] for z in zs], 0)[cross].mean()):.1f}"
                                         if len(zs := seeds_of(cfg_name(blk(L, 0, R) if R > 1 else blk(L, 0)), tb)) == len(SEEDS) else "–")
                         for R in RS)]
        L_ += ["\n_Best bits per round (B / best R):_ " +
               ", ".join(f"B = {B}: {B // r} bits × {r}" for B, r in best_by_B.items())]
    L_ += ["\n_R = 16 did not train_: 16 stacked BiLSTM passes give test UAS of about 31–42% with "
           "messages (logs/law.log), below the no-message 1-pass model, so R = 16 cells are "
           "optimisation failures, not evidence about rounds. Best R is taken over R ≤ 8."]
    (ROOT / "REPORT_law.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "report"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--treebank", default="en_ewt")
    ap.add_argument("--enc", choices=["tf"])
    ap.add_argument("--L", nargs="+", type=int, default=LS)
    ap.add_argument("--R", nargs="+", type=int, default=RS)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    load("uas", a.treebank)
    P = plan(a.L, a.R, a.enc)
    jobs = [(nm, s) for s in SEEDS for nm in P]
    f = lambda j: (j, run("uas", j[0], j[1], out=OUT, cfg=P[j[0]], treebank=a.treebank)[1])
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
