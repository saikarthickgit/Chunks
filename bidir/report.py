"""Aggregate results/ into REPORT.md (every number below is computed from saved runs).

    python -m bidir.report
"""
import json
from collections import defaultdict

import numpy as np

from .data import ROOT
from .edge import OUT as EDGE, prepare
from .wsd import OUT as WSD, PLACEMENTS, WSD_DESIGNS
from .speed import OUT as SPEED

TB = "en_ewt"
B = 5000
PS = (0.1, 0.25, 0.5, 0.75, 0.9)


# ---------------------------------------------------------------- edge helpers
class Edge:
    def __init__(self, neg):
        d = prepare(TB, neg)
        self.pairs = d["test"]["pairs"]
        self.n = np.array([len(d["test"]["enc"][s][0]) for s in self.pairs[:, 0]])
        self.sent = self.pairs[:, 0]
        self.neg, self.cache = neg, {}

    def correct(self, design):
        """(seeds, pairs) correctness, or None if the design was not run."""
        if design not in self.cache:
            files = sorted((EDGE / TB / self.neg / design).glob("seed*.npz"))
            self.cache[design] = np.stack(
                [(np.load(f)["prob"] > 0.5) == self.pairs[:, 3] for f in files]) if files else None
        return self.cache[design]

    def cross(self, p):
        s = np.clip(np.round(self.n * p), 1, self.n - 1)
        return (self.pairs[:, 1] < s) != (self.pairs[:, 2] < s)

    def acc(self, design, mask=None):
        c = self.correct(design)
        if c is None:
            return None
        c = c if mask is None else c[:, mask]
        per_seed = c.mean(1) * 100
        return per_seed.mean(), per_seed.std(), len(per_seed)

    def diff(self, a, b, mask=None, seed=0):
        """Mean and 95% sentence-bootstrap CI of acc(a) - acc(b), seed-averaged per pair."""
        ca, cb = self.correct(a), self.correct(b)
        if ca is None or cb is None:
            return None
        m = np.ones(len(self.sent), bool) if mask is None else mask
        dlt = ca.mean(0)[m] - cb.mean(0)[m]
        sid = np.unique(self.sent[m], return_inverse=True)[1]
        S = sid.max() + 1
        num, den = np.bincount(sid, dlt, S), np.bincount(sid, None, S)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, S, (B, S))
        boot = num[idx].sum(1) / den[idx].sum(1)
        return 100 * dlt.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)


def fa(a):
    return "–" if a is None else f"{a[0]:.1f} ({a[1]:.1f})"


def fd(d):
    return "–" if d is None else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def part_a():
    L = ["## A. Linking words (edge existence, UD English EWT)",
         "Accuracy % as mean (s.d.) over seeds; differences are seed-averaged with a 95% paired "
         "sentence-bootstrap CI (5000 resamples). *Cross pairs* = pairs whose two words fall on "
         "different sides of the cut. *Random* = random negatives, *hard* = nearest wrong head with "
         "the gold head's UPOS."]
    R, H = Edge("random"), Edge("hard")
    xm = R.cross(0.5)

    L += ["\n### 1. Overlap at the middle (random negatives)",
          table(["design", "all pairs", "cross pairs", "cross pairs − full"],
                [[d, fa(R.acc(d)), fa(R.acc(d, xm)), fd(R.diff(d, "full", xm))] for d in
                 ["split_none_p0.5", "split_overlap_p0.5", "split_ctrl_p0.5", "split_seam_p0.5",
                  "full"]]),
          "`split_ctrl` gives the head a note of the same size taken from the sentence ends "
          "([F_0; B_{n-1}]), i.e. outside every pair."]

    rows = []
    for p in PS:
        d = f"split_overlap_p{p}"
        rows.append([p, fa(R.acc(d)), fa(R.acc(d, R.cross(p))), fd(R.diff(d, "full"))])
    L += ["\n### 2. Position of the overlap (random negatives)",
          table(["cut p", "all pairs", "cross pairs (own cut)", "all − full"], rows)]

    L += ["\n### 3. Half-way reading (random negatives)",
          table(["design", "all pairs", "− full"],
                [[d, fa(R.acc(d)), fd(R.diff(d, "full"))] for d in
                 ["split_none_p0.5", "split_seam_p0.5", "split_overlap_p0.5", "full"]])]

    rows = [[f"split_seam_p{p}", fa(H.acc(f"split_seam_p{p}")),
             fd(H.diff(f"split_seam_p{p}", "full")), fd(H.diff(f"split_seam_p{p}", "bwd"))]
            for p in PS]
    rows += [[d, fa(H.acc(d)), fd(H.diff(d, "full")), fd(H.diff(d, "bwd"))]
             for d in ["split_none_p0.5", "split_overlap_p0.5", "fwd", "bwd", "full"]]
    L += ["\n### 4. Split points on the hard test (F over 1..s, B over s+1..n, seam note)",
          table(["design", "hard acc", "− full", "− bwd only"], rows)]

    rows = []
    for E in (R, H):
        for d in ["full_small", "split_seam_p0.5", "split_overlap_p0.5"]:
            rows.append([E.neg, d, fa(E.acc(d)), fd(E.diff(d, "full"))])
    L += ["\n### 5. Smaller full BiLSTM (hidden 90 per direction, ≈ the LSTM FLOPs of one "
          "128-unit pass)", table(["negatives", "design", "acc", "− full"], rows)]

    rows = [[E.neg, d, fa(E.acc(d)), fd(E.diff(d, "full"))] for E in (R, H)
            for d in ["fwd2_none_p0.5", "fwd2_seam_p0.5", "split_none_p0.5", "split_seam_p0.5",
                      "fwd", "bwd"]]
    L += ["\n### 6. Two forward chunks F(1→s) + F'(s+1→n)",
          table(["negatives", "design", "acc", "− full"], rows)]

    buckets = [(2, 10), (11, 20), (21, 30), (31, 10**6)]
    rows = []
    for E in (R, H):
        for d in ["split_none_p0.5", "split_seam_p0.5", "split_overlap_p0.5", "full_small"]:
            rows.append([E.neg, d] + [fd(E.diff(d, "full", (E.n >= lo) & (E.n <= hi)))
                                      for lo, hi in buckets])
    L += ["\n### 7. Short vs long sentences (difference to full, by sentence length)",
          table(["negatives", "design", "2–10", "11–20", "21–30", "31+"], rows),
          "Pairs per bucket: " + ", ".join(
              f"{lo}–{hi if hi < 10**6 else '∞'}: {int(((R.n >= lo) & (R.n <= hi)).sum())}"
              for lo, hi in buckets)]
    runs = [json.loads(f.read_text()) for f in (EDGE / TB).glob("*/*/seed*.json")]
    L += [f"\nEdge runs: {len(runs)}; best dev epoch range "
          f"{min(r['best_epoch'] for r in runs)}–{max(r['best_epoch'] for r in runs)} (0-based)."]
    return L


def part_b():
    f = SPEED / "speed.json"
    if not f.exists():
        return ["## B. Speed and memory", "_not run_"]
    s = json.loads(f.read_text())
    L = ["## B. Speed and memory",
         f"CPU threads {s['meta']['cpu_threads']}, GPU {s['meta']['gpu']}; batch 1, untrained "
         f"weights, all n(n−1)… ordered pairs scored in chunks of {s['meta']['rows_per_chunk']} "
         "rows; fastest of 10 runs after a warm-up."]
    T = {(r["device"], r["design"], r["n"]): r for r in s["timing"]}
    designs = sorted({r["design"] for r in s["timing"]}, key=lambda d: (d != "full", d))
    for dev in ("cpu", "cuda"):
        ns = sorted({r["n"] for r in s["timing"] if r["device"] == dev})
        if not ns:
            continue
        rows = []
        for d in designs:
            rows.append([d] + [
                f"{T[dev, d, n]['encoder_s']*1e3:.1f} / {T[dev, d, n]['pairs_s']*1e3:.0f}"
                f" ({T[dev, d, n]['encoder_s'] / T[dev, 'full', n]['encoder_s']:.2f}×)"
                for n in ns])
        share = [r["pair_share"] for r in s["timing"] if r["device"] == dev]
        L += [f"\n### {'8. CPU' if dev == 'cpu' else 'GPU'} time: encoder ms / pair scoring ms "
              "(encoder time relative to full)",
              table(["design"] + [str(n) for n in ns], rows),
              f"Pair scoring share of total time: {100*min(share):.1f}–{100*max(share):.1f}%."]
    rows = [[r["design"], r["part"], f"{r['cpu_peak_rss_growth_mb']:.0f}",
             f"{r.get('gpu_peak_mb', float('nan')):.0f}"] for r in s["memory"]]
    L += [f"\n### 9. Peak memory at n = {s['memory'][0]['n']} words (MB)",
          table(["design", "part", "CPU peak RSS growth", "GPU peak allocated"], rows)]
    return L


def load_wsd(name):
    return [json.loads(f.read_text()) for f in sorted(WSD.glob(f"{name}_seed*.json"))]


def part_c():
    L = ["## C. “Which bank?” (generated sentences)"]
    runs = load_wsd("placements")
    if runs:
        acc = defaultdict(list)
        pred = {}
        for r in runs:
            for x in r["placements"]:
                acc[x["design"], x["placement"]].append(100 * x["acc"])
                pred[x["design"], x["placement"]] = x["predicted_right"]
        rows, match = [], 0
        for d in WSD_DESIGNS:
            cells = []
            for p in PLACEMENTS:
                m = np.mean(acc[d, p])
                ok = (m >= 90) if pred[d, p] else (m <= 65)
                match += ok
                cells.append(f"{m:.0f}{'✓' if pred[d, p] else '✗'}{'' if ok else ' ≠'}")
            rows.append([d] + cells)
        L += [f"\n### 10. Six placements × seven designs ({len(runs)} seeds; 12 words, cut after word 6)",
              "Cell = accuracy %; ✓/✗ = predicted right/wrong (does any state the classifier sees "
              "read the clue?); ≠ marks a mismatch (predicted right but < 90, or wrong but > 65).",
              table(["design"] + [p.split(" ", 1)[0] for p in PLACEMENTS], rows),
              "\n".join(f"- {p}: bank at {b+1}, clue at {c+1}" for p, (b, c) in PLACEMENTS.items()),
              f"\n**{match} of {len(rows) * len(PLACEMENTS)} cells match the prediction.**"]
        sw = defaultdict(lambda: defaultdict(list))
        for r in runs:
            for p, v in r["swap"].items():
                for k in ("flip_swap_note", "flip_swap_bank_state"):
                    sw[p][k].append(100 * v[k])
        L += ["\n### 11. Swap test (split + seam): % answers flipped",
              table(["placement", "swap seam note", "swap state at bank"],
                    [[p, f"{np.mean(v['flip_swap_note']):.1f}",
                      f"{np.mean(v['flip_swap_bank_state']):.1f}"] for p, v in sw.items()])]
    runs = load_wsd("two_banks")
    if runs:
        rows = []
        for d in WSD_DESIGNS:
            xs = [x for r in runs for x in r["two_banks"] if x["design"] == d]
            sel = lambda f: [x["correct"] for x in xs if f(x)]
            pct = lambda v: f"{100*np.mean(v):.1f}" if v else "–"
            rows.append([d, pct(sel(lambda x: True)),
                         pct(sel(lambda x: x["own_state_read_clue"])),
                         pct(sel(lambda x: not x["own_state_read_clue"])),
                         pct(sel(lambda x: not x["own_state_read_clue"] and not x["same"]))])
        L += [f"\n### 12. Two banks in one sentence ({len(runs)} seeds; 16 words)",
              table(["design", "all", "own state read its clue", "it did not",
                     "did not, opposite senses"], rows),
              "For seam designs, “did not” are the cases only the shared note can answer; a note "
              "that merely held both clues without order would sit near 50% on opposite senses."]
    runs = load_wsd("long")
    if runs:
        bk = [(1, 5), (6, 15), (16, 30), (31, 99)]
        rows = []
        for d in WSD_DESIGNS:
            xs = [x for r in runs for x in r["long"] if x["design"] == d]
            sm = [x for r in runs for x in r["long_summary"] if x["design"] == d]
            rows.append([d, f"{100*np.mean([x['test_acc'] for x in sm]):.1f}",
                         f"{100*np.mean([x['train_acc'] for x in sm]):.1f}"] +
                        [f"{100*np.mean([x['correct'] for x in xs if lo <= x['dist'] <= hi]):.1f}"
                         for lo, hi in bk])
        L += [f"\n### 13. Long varied sentences (55–70 words; bank, bat, crane, mouse; "
              f"{len(runs)} seeds, ≤30 epochs)",
              table(["design", "test", "train", "clue 1–5", "6–15", "16–30", "31+"], rows)]
    return L


def main():
    L = ["# Bi_direction results", "_Generated by `python -m bidir.report`; do not edit by hand._\n"]
    L += part_a() + [""] + part_b() + [""] + part_c()
    (ROOT / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
