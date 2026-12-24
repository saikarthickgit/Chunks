"""REPORT_channel.md from results/channel (see bidir/channel.py for the designs).

Accuracy = mean (s.d.) over seeds. Effects that compare arcs use seed-averaged correctness per arc
and a 95% sentence-bootstrap CI (2000 resamples).
"""
import json

import numpy as np

from .channel import BITS, LS, OUT, QBITS, RBITS, chunk_ids_np, configs
from .data import ROOT

TASKS = {"uas": "head selection (UAS, UD EWT)", "edge": "edge existence, hard negatives"}
LEN_BINS = [1, 2, 3, 5, 9, 10**6]  # arc length bins [1], [2], [3,4], [5,8], [9,)
SENT_BINS = [0, 11, 21, 31, 10**6]  # sentence length bins
N_BOOT = 2000


def load_runs(task):
    runs = {}
    for f in sorted((OUT / task).glob("*/seed*.npz")):
        j = json.loads(f.with_suffix(".json").read_text())
        runs.setdefault(j["name"], []).append((j, np.load(f)))
    return runs


def arcs(task, c, z):
    """Per-item arrays: sentence id, crossing, arc length, sentence length, stratum label."""
    if task == "uas":
        keep = z["gold"] >= 0  # ROOT arcs have no position
        i, j, n = z["dep"][keep], z["gold"][keep], z["n"][keep]
        return dict(keep=keep, sid=z["sid"][keep], i=i, j=j, n=n, lab=np.zeros_like(i))
    return dict(keep=np.ones(len(z["y"]), bool), sid=z["sid"], i=z["i"], j=z["j"], n=z["n"],
                lab=z["y"].astype(int))


def correct(task, z):
    return (z["gold"] == z["pred"]) if task == "uas" else ((z["prob"] > 0.5) == z["y"])


def per_item(task, rs):
    """Seed-averaged correctness per item (items are in the same order in every seed)."""
    return np.mean([correct(task, z) for _, z in rs], 0)


def acc(rs):
    a = [100 * j["test_acc"] for j, _ in rs]
    return np.mean(a), np.std(a)


def fmt(rs):
    if not rs:
        return "–"
    m, s = acc(rs)
    return f"{m:.1f} ({s:.1f})"


def bits_per_sentence(c, z):
    """Mean bits that cross boundaries per test sentence."""
    if c["kind"] == "full":
        return 0.0
    if c.get("policy"):
        qb, rb = c.get("qb", QBITS), c.get("rb", RBITS)
        return float(z["sent_req"].mean() * ((qb or 64 * 32) + (rb or 64 * 32)))
    chunks = [len(np.unique(chunk_ids_np(c, np.arange(n), np.full(n, n)))) for n in z["sent_n"]]
    return float(np.mean(chunks) * c["d"] * (c["q"] or 32))


def boot(sid, vals, stat, rng):
    """95% CI of stat(mask) over sentence resamples; vals is a dict of per-item arrays."""
    u, inv = np.unique(sid, return_inverse=True)
    out = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
        out.append(stat({k: v for k, v in vals.items()}, w))
    return np.percentile(out, [2.5, 97.5])


def strat_gap(ok, cross, alen, slen, lab, w=None):
    """Cross − within accuracy, averaged over (arc length x sentence length x label) strata that
    contain both kinds, weighted by the number of crossing items."""
    w = np.ones_like(ok) if w is None else w
    lb, sb = np.digitize(alen, LEN_BINS), np.digitize(slen, SENT_BINS)
    key = (lb * 10 + sb) * 2 + lab
    tot = num = 0.0
    for k in np.unique(key):
        m = key == k
        wc, ww = w * (m & cross), w * (m & ~cross)
        if wc.sum() == 0 or ww.sum() == 0:
            continue
        g = (ok * wc).sum() / wc.sum() - (ok * ww).sum() / ww.sum()
        tot, num = tot + wc.sum(), num + wc.sum() * g
    return 100 * num / tot if tot else float("nan")


# ---------------------------------------------------------------- sections
def sec_bandwidth(task, runs, C, L, figs):
    rows = [("full", None)] + [(f"half0.5", "two halves")] + [(f"L{x}o0", f"blocks of {x}")
                                                            for x in LS]
    L += [f"\n### 1a. Accuracy vs message size ({TASKS[task]})\n",
          "Every chunk sends d sign bits (q = 1). Bits per sentence = chunks × d.\n",
          "| chunking | " + " | ".join(f"{b} bits" for b in BITS) + " | full BiLSTM | "
          "gap closed by 256 bits |", "|---|" + "---|" * (len(BITS) + 2)]
    full = runs.get("full")
    curves = {}
    for pre, label in rows[1:]:
        cells, ys = [], {}
        for b in BITS:
            rs = runs.get(f"{pre}_d{b}q1")
            cells.append(fmt(rs))
            if rs:
                ys[b] = acc(rs)[0]
        curves[label] = ys
        closed = "–"
        if full and 0 in ys and 256 in ys and acc(full)[0] > ys[0]:
            closed = f"{100 * (ys[256] - ys[0]) / (acc(full)[0] - ys[0]):.0f}%"
        L.append(f"| {label} | " + " | ".join(cells) + f" | {fmt(full)} | {closed} |")
    L += ["\n### 1b. Same channel size, different number formats (blocks of 4)\n",
          "q = bits per number; q = 0 is a float32 number (counted as 32 bits).\n",
          "| d numbers | q = 1 | q = 2 | q = 4 | q = 8 | float32 |", "|---|---|---|---|---|---|"]
    grid = []
    for d in (1, 4, 16, 64):
        cells = []
        for q in (1, 2, 4, 8, 0):
            rs = runs.get(f"L4o0_d{d}q{q}")
            cells.append(f"{fmt(rs)} [{d * (q or 32)}b]" if rs else "–")
            if rs:
                grid.append((d, q, d * (q or 32), acc(rs)[0]))
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    figs["bandwidth"] = (curves, grid, acc(full)[0] if full else None)


def sec_structure(task, runs, C, L, rng):
    L += [f"\n### 2a. Crossing vs within-chunk arcs at equal arc and sentence length "
          f"({TASKS[task]})\n",
          "Gap = accuracy on crossing arcs − within-chunk arcs, averaged over strata of arc length "
          "× sentence length" + (" × label" if task == "edge" else "") + ". *Full BiLSTM, same "
          "cut* uses the full model's predictions with the same chunk labels (no boundary exists "
          "there), so *split − full* is the boundary's own cost.\n",
          "| chunking | message | crossing arcs | raw gap | stratified gap | full BiLSTM, same cut "
          "| split − full [95% CI] |", "|---|---|---|---|---|---|---|"]
    full = runs.get("full")
    okf = per_item(task, full) if full else None
    for pre in ["half0.5"] + [f"L{x}o0" for x in LS]:
        for b in (0, 16):
            name = f"{pre}_d{b}q1"
            if name not in runs:
                continue
            c, z = C[name], runs[name][0][1]
            a = arcs(task, c, z)
            ok = per_item(task, runs[name])[a["keep"]]
            cross = chunk_ids_np(c, a["i"], a["n"]) != chunk_ids_np(c, a["j"], a["n"])
            alen, sl = np.abs(a["i"] - a["j"]), a["n"]
            raw = 100 * (ok[cross].mean() - ok[~cross].mean())
            g = strat_gap(ok, cross, alen, sl, a["lab"])
            if okf is not None:
                of = okf[a["keep"]]
                gf = strat_gap(of, cross, alen, sl, a["lab"])
                diff = lambda v, w: strat_gap(ok, cross, alen, sl, a["lab"], w) - \
                    strat_gap(of, cross, alen, sl, a["lab"], w)
                lo, hi = boot(a["sid"], {}, diff, rng)
                fl = f"{gf:+.1f}"
                dd = f"{g - gf:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            else:
                fl = dd = "–"
            L.append(f"| {pre} | {b} bits | {100 * cross.mean():.0f}% | {raw:+.1f} | {g:+.1f} | "
                     f"{fl} | {dd} |")

    L += [f"\n### 2b. The same arcs under a shifted grid ({TASKS[task]})\n",
          "Two models with the same block length, the grid shifted by L/2. An arc that crosses "
          "under one grid and not the other is a *switcher*; its effect is accuracy in the model "
          "where it stays inside a chunk − accuracy in the model where it crosses (both "
          "directions pooled, so model-level differences cancel). *Stayers* are arcs inside a "
          "chunk under both grids: their difference between the two models is the control.\n",
          "| block | message | switchers | within − crossing [95% CI] | stayers: o=L/2 − o=0 |",
          "|---|---|---|---|---|"]
    for x in LS:
        for b in (0, 16):
            A, B = runs.get(f"L{x}o0_d{b}q1"), runs.get(f"L{x}o{x // 2}_d{b}q1")
            if not A or not B:
                continue
            cA, cB = C[f"L{x}o0_d{b}q1"], C[f"L{x}o{x // 2}_d{b}q1"]
            a = arcs(task, cA, A[0][1])
            okA, okB = per_item(task, A)[a["keep"]], per_item(task, B)[a["keep"]]
            xA = chunk_ids_np(cA, a["i"], a["n"]) != chunk_ids_np(cA, a["j"], a["n"])
            xB = chunk_ids_np(cB, a["i"], a["n"]) != chunk_ids_np(cB, a["j"], a["n"])
            sw = xA != xB
            eff = np.where(xA, okB - okA, okA - okB)  # within-model − crossing-model
            st = ~xA & ~xB
            stat = lambda v, w: 100 * (eff * w * sw).sum() / (w * sw).sum()
            lo, hi = boot(a["sid"], {}, stat, rng)
            L.append(f"| {x} | {b} bits | {sw.sum()} | {100 * eff[sw].mean():+.1f} "
                     f"[{lo:+.1f}, {hi:+.1f}] | "
                     f"{f'{100 * (okB - okA)[st].mean():+.1f}' if st.any() else '– (none)'} |")


def sec_predict(task, runs, C, L):
    """Fit P(correct | crossing, arc-length bin, label, bits) on blocks of 4; predict the other
    chunkings from their own arcs."""
    items = "non-ROOT arcs" if task == "uas" else "items"
    L += [f"\n### 2c. Predicting accuracy from crossing arcs ({TASKS[task]})\n",
          "A lookup model fitted on blocks of 4 only: accuracy of an arc given whether it crosses, "
          "its length bin" + (", its label" if task == "edge" else "") + " and the message size. "
          f"Applied to each other chunking's own {items}, it predicts that chunking's accuracy on "
          f"those {items}.\n"]
    L += ["| chunking | bits | crossing arcs | predicted | measured | error |",
          "|---|---|---|---|---|---|"]
    errs = []
    for b in BITS:
        fit = f"L4o0_d{b}q1"
        if fit not in runs:
            continue
        a = arcs(task, C[fit], runs[fit][0][1])
        ok = per_item(task, runs[fit])[a["keep"]]
        cr = chunk_ids_np(C[fit], a["i"], a["n"]) != chunk_ids_np(C[fit], a["j"], a["n"])
        key = lambda cr, i, j, lab: (np.digitize(np.abs(i - j), LEN_BINS) * 2 + cr) * 2 + lab
        k = key(cr, a["i"], a["j"], a["lab"])
        table = {kk: ok[k == kk].mean() for kk in np.unique(k)}
        for pre in ["half0.5", "L2o0", "L8o0", "L16o0"]:
            nm = f"{pre}_d{b}q1"
            if nm not in runs:
                continue
            a2 = arcs(task, C[nm], runs[nm][0][1])
            ok2 = per_item(task, runs[nm])[a2["keep"]]
            cr2 = chunk_ids_np(C[nm], a2["i"], a2["n"]) != chunk_ids_np(C[nm], a2["j"], a2["n"])
            k2 = key(cr2, a2["i"], a2["j"], a2["lab"])
            pred = np.array([table.get(kk, np.nan) for kk in k2])
            m = ~np.isnan(pred)
            p, meas = 100 * pred[m].mean(), 100 * ok2[m].mean()
            errs.append(p - meas)
            L.append(f"| {pre} | {b} | {100 * cr2.mean():.0f}% | {p:.1f} | {meas:.1f} | "
                     f"{p - meas:+.1f} |")
    if errs:
        L.append(f"\nMean absolute error {np.mean(np.abs(errs)):.2f} points over {len(errs)} "
                 "(chunking, bits) cells.")


def sec_adaptive(task, runs, C, L, figs):
    L += [f"\n### 3. Adaptive requests vs fixed broadcast ({TASKS[task]}, blocks of 4)\n",
          f"A request costs {QBITS + RBITS} bits ({QBITS}-bit query, {RBITS}-bit reply). "
          "*Requests* = measured share of words that asked. Broadcast rows are 1a's sign-bit "
          "messages. Bits = mean crossing bits per test sentence (float numbers counted as 32 "
          "bits).\n",
          "| method | rate | requests | bits / sentence | accuracy | crossing arcs |",
          "|---|---|---|---|---|---|"]
    pts = {}
    for name, c in C.items():
        if c.get("exp") != 3 and not (name.startswith("L4o0_d") and name.endswith("q1")
                                      and "_" not in name[5:]):
            continue
        rs = runs.get(name)
        if not rs:
            continue
        a = arcs(task, c, rs[0][1])
        ok = per_item(task, rs)[a["keep"]]
        cr = chunk_ids_np(c, a["i"], a["n"]) != chunk_ids_np(c, a["j"], a["n"])
        if c.get("policy"):
            req = np.mean([zz["sent_req"].sum() / zz["sent_n"].sum() for _, zz in rs])
            method, rate = c["policy"], c["rate"]
            if "qb" in c:
                method += (" (float query+reply, 64 numbers each)" if c["qb"] == 0 else
                           f" ({c['qb']}-bit query, {c['rb']}-bit reply)")
        else:
            req, method, rate = 0.0, f"broadcast d={c['d']}", "–"
        bits = np.mean([bits_per_sentence(c, zz) for _, zz in rs])
        m = acc(rs)[0]
        pts.setdefault(method if c.get("policy") else "broadcast", []).append((bits, m))
        L.append(f"| {method} | {rate} | {100 * req:.1f}% | "
                 f"{bits:.0f} | {fmt(rs)} | "
                 f"{100 * ok[cr].mean():.1f} |")
    full = runs.get("full")
    if full:
        L.append(f"| full BiLSTM | – | – | – | {fmt(full)} | – |")
    figs["adaptive"] = pts
    # which words ask? (uas: word's own head or a dependent across a boundary)
    if task == "uas":
        L += ["\nWho asks (learned router, blocks of 4): request rate among words whose own "
              "gold arc crosses a boundary vs words whose arc stays inside.\n",
              "| rate | crossing words | within words | lift |", "|---|---|---|---|"]
        for r in (0.05, 0.1, 0.2, 0.4):
            nm = f"L4o0_d0q1_learned{r}"
            if nm not in runs:
                continue
            c = C[nm]
            ys, ns = [], []
            for _, z in runs[nm]:
                keep = z["gold"] >= 0
                cr = chunk_ids_np(c, z["dep"], z["n"]) != chunk_ids_np(c, np.maximum(z["gold"], 0),
                                                                       z["n"])
                cr &= keep
                ys.append(z["sel"][cr].mean())
                ns.append(z["sel"][keep & ~cr].mean())
            y, nn_ = np.mean(ys), np.mean(ns)
            L.append(f"| {r} | {100 * y:.1f}% | {100 * nn_:.1f}% | {y / max(nn_, 1e-9):.2f}× |")


def plot(figs_by_task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = list(figs_by_task)
    fig, axes = plt.subplots(len(tasks), 3, figsize=(13, 3.6 * len(tasks)), squeeze=False)
    for row, task in zip(axes, tasks):
        f = figs_by_task[task]
        curves, grid, full = f["bandwidth"]
        ax = row[0]
        for k, (label, ys) in enumerate(curves.items()):
            xs = sorted(ys)
            ax.plot([max(x, 0.5) for x in xs], [ys[x] for x in xs], "o-", label=label, color=f"C{k}")
        if full:
            ax.axhline(full, color="k", ls="-.", label="full BiLSTM")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits per chunk message (0 plotted at 0.5)")
        ax.set_ylabel(f"{task} accuracy %")
        ax.set_title("1a. message size")
        ax.legend(fontsize=7)
        ax = row[1]
        for q, mk, lab in ((1, "o", "q=1"), (2, "s", "q=2"), (4, "^", "q=4"), (8, "D", "q=8"),
                           (0, "x", "float32 (32 b/number)")):
            pts = sorted((t, a) for d, qq, t, a in grid if qq == q)
            if pts:
                ax.plot(*zip(*pts), mk + "-", label=lab, alpha=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits per chunk message (d × q)")
        ax.set_title("1b. number format, blocks of 4")
        ax.legend(fontsize=7)
        ax = row[2]
        for k, (lab, pts) in enumerate(sorted(f["adaptive"].items())):
            pts = sorted((max(b, 1), a) for b, a in pts)
            if pts:
                ax.plot(*zip(*pts), "o-", label=lab, color=f"C{k}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits crossing per sentence (0 plotted at 1)")
        ax.set_title("3. requests vs broadcast, blocks of 4")
        ax.legend(fontsize=7)
        for ax in row:
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "channel_curves.png", dpi=150)


def report():
    C = configs()
    rng = np.random.default_rng(0)
    L = ["# How much must cross a chunk boundary?",
         "_Generated by `python -m bidir.channel report`; do not edit by hand._\n",
         "One BiLSTM reads inside every chunk; only what is sent crosses a boundary (see "
         "`bidir/channel.py`). Accuracy % = mean (s.d.) over seeds, best dev epoch. "
         "*Crossing arcs* = gold arc (uas) or pair (edge) whose two words are in different "
         "chunks."]
    figs = {}
    for task in TASKS:
        runs = load_runs(task)
        if not runs:
            continue
        seeds = sorted({len(v) for v in runs.values()})
        L.append(f"\n## {TASKS[task]}  \nruns: {sum(len(v) for v in runs.values())}, seeds per "
                 f"config: {seeds}")
        figs[task] = {}
        sec_bandwidth(task, runs, C, L, figs[task])
        sec_structure(task, runs, C, L, rng)
        sec_predict(task, runs, C, L)
        sec_adaptive(task, runs, C, L, figs[task])
    plot(figs)
    L.append("\n![curves](channel_curves.png)")
    (ROOT / "REPORT_channel.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
