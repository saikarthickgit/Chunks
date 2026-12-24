"""Paper figures from saved results only (no hand-typed numbers).
    python paper/make_figures.py   -> paper/figures/*.pdf"""
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
C = {"R2": "#9ecae1", "R4": "#4292c6", "R8": "#08519c", "aux": "#08306b", "once": "#e6550d",
     "b0": "#969696", "d2": "#a1d99b", "d3": "#31a354", "d8": "#006d2c"}


def acc(d, nm):
    js = [json.loads(f.read_text()) for f in sorted((d / nm).glob("seed*.json"))]
    a = 100 * np.array([[j["test_acc"][str(k)] for k in range(1, 7)] for j in js])
    return a.mean(0), a.min(0), a.max(0)


def pointer():
    d, ks = ROOT / "results" / "pointer2_n16_k6", np.arange(1, 7)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.0), sharey=True,
                           gridspec_kw=dict(wspace=0.95))
    for a_, rows, title in [
        (ax[0], [("R2_b4", "2 rounds × 4 bits", C["R2"], "-o"), ("R4_b4", "4 rounds × 4 bits", C["R4"], "-o"),
                 ("R8_b4", "8 rounds × 4 bits", C["R8"], "-o"),
                 ("R8_b4_aux", "8 rounds + aux loss", C["aux"], "--s"),
                 ("R8_b4_once", "32 bits in 1 exchange", C["once"], "-^"),
                 ("R8_b0", "8 passes, no bits", C["b0"], ":x")], "(a) two chunks, bits cross a cut"),
        (ax[1], [("full_d2", "depth 2", C["d2"], "-o"), ("full_d3", "depth 3", C["d3"], "-o"),
                 ("full_d8", "depth 8", C["d8"], "-o")], "(b) one model sees both tables")]:
        for nm, lab, col, sty in rows:
            m, lo, hi = acc(d, nm)
            a_.plot(ks, m, sty, color=col, label=lab, ms=3, lw=1.2)
            a_.fill_between(ks, lo, hi, color=col, alpha=0.15, lw=0)
        a_.axhline(100 / 16, color="k", lw=0.5, ls=":")
        a_.set_xlabel("hops k"); a_.set_title(title, fontsize=8); a_.set_xticks(ks)
    for a_ in ax:
        a_.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=2.2)
    ax[0].set_ylabel("test accuracy (%)"); ax[0].text(6.1, 100 / 16 + 2, "chance", fontsize=6, ha="right")
    fig.subplots_adjust(left=0.08, right=0.83, bottom=0.2, top=0.88)
    fig.savefig(FIG / "pointer_n16.pdf"); plt.close(fig)


def law_table(title_prefix, L):
    t = (ROOT / "REPORT_law.md").read_text()
    sec = t.split(f"## {title_prefix}, blocks of {L}")[1].split("\n## ")[0]
    rows = {}
    for line in sec.splitlines():
        m = re.match(r"\| (\d+) \| (.*)", line)
        if m:
            cells = [c.strip() for c in m.group(2).split("|")]
            rows[int(m.group(1))] = [float(c.split()[0]) for c in cells[:4]]  # R = 1, 2, 4, 8
    dep = re.search(r"Depth only.*?:_ (.*)", sec)
    dep = [float(x) for x in re.findall(r"R = (?:1|2|4|8): ([\d.]+)", dep.group(1))] if dep else None
    return rows, dep


def law():
    Rs = [1, 2, 4, 8]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.2), sharey=False)
    for a_, L in zip(ax, (2, 4)):
        rows, dep = law_table("BiLSTM, UD English EWT", L)
        for B, col in zip(sorted(rows), ("#c6dbef", "#4292c6", "#08306b")):
            a_.plot(Rs, rows[B], "-o", color=col, ms=3, lw=1.2, label=f"{B} bits per chunk")
        if dep:
            a_.plot(Rs, dep, ":x", color=C["b0"], ms=3, lw=1, label="same passes, no bits")
        a_.set_xscale("log", base=2); a_.set_xticks(Rs); a_.set_xticklabels(Rs)
        a_.set_xlabel("rounds R (bits per round = B / R)")
        a_.set_title(f"(%s) English EWT, chunks of {L} words" % "ab"[L // 4], fontsize=8)
    ax[0].set_ylabel("crossing-arc error (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(FIG / "budget_flat.pdf"); plt.close(fig)


def tradeoff():
    """Accuracy at k = 2 and k = 4 against total bits sent per chunk: one exchange (plain and
    taught the table) vs R rounds. Total bits = R * b for rounds, R * b for once."""
    d = ROOT / "results" / "pointer2_n16_k6"
    series = [("1 exchange", [f"R8_b{b}_once" for b in (2, 4, 8, 16, 32)], C["once"], "-^"),
              ("1 exchange + table loss", [f"R8_b{b}_once_tab" for b in (8, 16, 32)], "#fd8d3c", "--^"),
              ("2 rounds", [f"R2_b{b}" for b in (4, 8, 16, 32, 64)], C["R2"], "-o"),
              ("4 rounds", [f"R4_b{b}" for b in (4, 8, 16, 32)], C["R4"], "-o"),
              ("8 rounds", [f"R8_b{b}" for b in (4, 8)], C["R8"], "-o")]
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
    for a_, k in zip(ax, (2, 3, 4)):
        for lab, nms, col, sty in series:
            xs, ms, lo, hi = [], [], [], []
            for nm in nms:
                c = nm.split("_")
                R, b = int(c[0][1:]), int(c[1][1:])
                m, l, h = acc(d.with_name(d.name + "_long") if "once" in nm and b >= 8 else d, nm)  # once from 64 bits: 100k steps
                xs.append(R * b); ms.append(m[k - 1]); lo.append(l[k - 1]); hi.append(h[k - 1])
            a_.plot(xs, ms, sty, color=col, ms=3, lw=1.2, label=lab)
            a_.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        a_.axvline(64, color="k", lw=0.5, ls="--")
        a_.set_xscale("log", base=2); a_.set_xticks([8, 16, 32, 64, 128, 256])
        a_.set_xticklabels([8, 16, 32, 64, 128, 256]); a_.set_title(f"k = {k} hops", fontsize=8)
        a_.set_xlabel("total bits per chunk")
    ax[0].text(70, 45, "whole table\n(64 bits)", fontsize=6)
    ax[0].set_ylabel("test accuracy (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(FIG / "tradeoff.pdf"); plt.close(fig)


def crossing_err(d, L):
    """per-seed crossing-arc error % for a head-selection run dir (masks as REPORT_rounds.md)"""
    import sys; sys.path.insert(0, str(ROOT))
    from bidir.rounds import masks
    out = []
    for f in sorted(d.glob("seed*.npz")):
        if not re.fullmatch(r"seed\d+\.npz", f.name):
            continue  # skip per-pass decoder files (seedN_rounds.npz)
        z = np.load(f)
        cross = masks("uas", z, L)[0]
        out.append(100 * (1 - (z["gold"] == z["pred"])[cross].mean()))
    return np.array(out)


def resources():
    """Bits x rounds x compute on one axis: crossing error against encoder passes (compute) for
    no bits, 128 bits sent once, and 128 bits spread over the passes (BiLSTM, EWT, 5 seeds);
    64 / 256 bits in R rounds from results/law (3 seeds). Vertical gaps at equal passes:
    0 bits -> once = amount; once -> rounds = timing (bits and passes matched)."""
    ru, lw = ROOT / "results" / "rounds" / "uas", ROOT / "results" / "law" / "uas"
    Rs = [1, 2, 4, 8]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=False)
    rows = []
    for a_, L in zip(ax, (2, 4)):
        z0 = lambda R: ru / (f"L{L}o0_d0q1" + (f"_R{R}" if R > 1 else ""))
        once = lambda R: ru / (f"L{L}o0_d128q1" + (f"_R{R}once" if R > 1 else ""))
        rnd = lambda R, B=128: (ru if B == 128 else lw) / (f"L{L}o0_d{B // R}q1" + (f"_R{R}" if R > 1 else ""))
        series = [("no bits (same passes)", z0, C["b0"], ":x"),
                  ("128 bits, one exchange", once, C["once"], "-^"),
                  ("128 bits in R rounds", rnd, C["R4"], "-o")]
        for lab, fn, col, sty in series:
            e = [crossing_err(fn(R), L) for R in Rs]
            m = [x.mean() for x in e]
            a_.plot(Rs, m, sty, color=col, ms=3, lw=1.2, label=lab)
            a_.fill_between(Rs, [x.min() for x in e], [x.max() for x in e], color=col, alpha=0.15, lw=0)
            rows.append((L, lab, [round(v, 2) for v in m], [len(x) for x in e]))
        for B, col in ((64, "#c6dbef"), (256, "#08306b")):
            e = [crossing_err(rnd(R, B), L) for R in Rs]
            m = [x.mean() for x in e]
            a_.plot(Rs, m, "--", color=col, lw=0.9, label=f"{B} bits in R rounds")
            rows.append((L, f"{B} bits rounds", [round(v, 2) for v in m], [len(x) for x in e]))
        f = crossing_err(ru / "full", L).mean()
        a_.axhline(f, color="k", lw=0.5, ls="-.")
        a_.text(8, f + 0.3, "no chunking", fontsize=6, ha="right")
        # annotate the three resources at R = 4
        e4 = {lab: crossing_err(fn(4), L).mean() for lab, fn, _, _ in series}
        a_.annotate("", xy=(4.4, e4["128 bits, one exchange"]), xytext=(4.4, e4["no bits (same passes)"]),
                    arrowprops=dict(arrowstyle="->", lw=0.7, color=C["once"]))
        a_.annotate("", xy=(4.4, e4["128 bits in R rounds"]), xytext=(4.4, e4["128 bits, one exchange"]),
                    arrowprops=dict(arrowstyle="->", lw=0.7, color=C["R4"]))
        a_.text(4.7, (e4["no bits (same passes)"] + e4["128 bits, one exchange"]) / 2, "amount", fontsize=6,
                color=C["once"], va="center")
        a_.text(5.0, e4["128 bits in R rounds"] - 0.25, "timing", fontsize=6,
                color=C["R4"], va="center")
        a_.set_xscale("log", base=2); a_.set_xticks(Rs); a_.set_xticklabels(Rs)
        a_.set_xlabel("encoder passes (compute)")
        a_.set_title(f"(%s) English EWT, chunks of {L} words" % "ab"[L // 4], fontsize=8)
    ax[0].set_ylabel("crossing-arc error (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(FIG / "resources.pdf"); plt.close(fig)
    (FIG / "resources_values.json").write_text(json.dumps(rows, indent=1))


def mode_score(n):
    """E[count of the most common value] / n for n uniform draws from n values (exact)."""
    from math import comb, factorial
    def none_above(m):          # P(every value occurs <= m times) = n!/n^n [x^n] (sum_{j<=m} x^j/j!)^n
        poly = [1.0] + [0.0] * n
        for _ in range(n):
            poly = [sum(poly[i - j] / factorial(j) for j in range(min(i, m) + 1)) for i in range(n + 1)]
        return poly[n] * factorial(n) / n ** n
    return 100 * sum(1 - none_above(m) for m in range(n)) / n


def stall():
    """(a) k = 2 score of untaught one-exchange models against table size, one dot per seed, with the
    score of always answering the sender's most common value. (b) n = 16, what was changed."""
    def runs(n, arm, steps=30000):
        return [100 * json.loads(f.read_text())["test_acc"]["2"]
                for f in sorted((ROOT / "results" / f"discover_n{n}" / arm).glob(f"seed*_{steps}.json"))]
    sizes = [4, 5, 6, 7, 8, 16, 32]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.15), gridspec_kw=dict(wspace=0.62, width_ratios=[1.15, 1]))
    x = np.arange(len(sizes))
    ax[0].plot(x, [mode_score(n) for n in sizes], "-", color="k", lw=1, label="most common value (predicted)")
    ax[0].plot(x, [100 / n for n in sizes], ":", color="k", lw=0.8, label="chance")
    for steps, mk, col, lab in [(30000, "o", C["once"], "one exchange, 30k steps"),
                                (120000, "x", C["R8"], "120k steps")]:
        pts = [(i + 0.09 * (j - 2), v) for i, n in enumerate(sizes) for j, v in enumerate(runs(n, "base", steps))]
        ax[0].plot(*zip(*pts), mk, color=col, ms=3.2 if mk == "o" else 4.5, label=lab, alpha=0.85)
    ax[0].set_xticks(x); ax[0].set_xticklabels(sizes); ax[0].set_ylim(0, 104)
    ax[0].set_xlabel("table size n"); ax[0].set_ylabel("accuracy at k = 2 (%)")
    ax[0].set_title("(a) one exchange, untaught", fontsize=8); ax[0].legend(fontsize=6, loc="upper right")
    rows = [("base", "base"), ("float", "no rounding"), ("deep", "4 layers first"), ("bc", "to all tokens"),
            ("deepbc", "4 layers + all tokens"), ("mq", "16 questions"), ("scaf", "rounds, faded out"),
            ("drop256", "taught, then not (256 b)")]
    for i, (arm, lab) in enumerate(rows):
        v = runs(16, arm)
        ax[1].plot(v, [i + 0.1 * (j - (len(v) - 1) / 2) for j in range(len(v))], "o", color=C["once"], ms=3.2, alpha=0.85)
    ax[1].axvline(mode_score(16), color="k", lw=1); ax[1].set_xlim(0, 104)
    ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r[1] for r in rows], fontsize=6.5); ax[1].invert_yaxis()
    ax[1].set_xlabel("accuracy at k = 2 (%)"); ax[1].set_title("(b) n = 16, what was changed", fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.88)
    fig.savefig(FIG / "stall.pdf"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    pointer(); law(); tradeoff(); stall()
    if any((ROOT / "results" / "rounds").rglob("seed*.npz")):
        resources()  # not in the drafts; needs per-sentence predictions, which are not in the repository
    print(sorted(p.name for p in FIG.iterdir()))
