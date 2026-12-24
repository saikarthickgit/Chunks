"""Real EWT test sentences where rounds fix a crossing arc that the same bits sent once miss.

BiLSTM, head selection, chunks of 2 words, 128 bits per chunk, 5 seeds (saved test predictions
from bidir/rounds.py). An arc is *fixed by rounds* if 4 x 32 gets it right in >= 4 of 5 seeds and
both "4 passes, 128 once" and "1 x 128" get it right in <= 1 of 5, and the same 4 passes
with no messages (4 x 0) also get it right in <= 1 of 5, so the arc needs communication and only
rounds deliver it. (Without the last condition, some examples were arcs that the no-message model
already gets right and that one big early message breaks: a different effect.) The reverse count (once right,
rounds wrong) is reported too, so the examples are not cherry-picked without a base rate.

    python -m bidir.examples        # -> REPORT_examples.md
"""
import numpy as np

from .data import ROOT, load_treebank

L = 2
RUNS = {"4x32": "L2o0_d32q1_R4", "once": "L2o0_d128q1_R4once", "1x128": "L2o0_d128q1",
        "4x0": "L2o0_d0q1_R4", "full": "full"}


def ok_rate(nm):
    zs = [np.load(f) for f in sorted((ROOT / "results" / "rounds" / "uas" / nm).glob("seed?.npz"))]
    z0 = zs[0]
    for z in zs[1:]:
        assert (z["sid"] == z0["sid"]).all() and (z["dep"] == z0["dep"]).all()
    return np.mean([z["gold"] == z["pred"] for z in zs], 0), z0, len(zs), zs


def main():
    sents = load_treebank("en_ewt")["test"]
    R = {k: ok_rate(v) for k, v in RUNS.items()}
    z = R["4x32"][1]
    for k in RUNS:
        assert (R[k][1]["sid"] == z["sid"]).all() and (R[k][1]["dep"] == z["dep"]).all(), k
    gold, dep, sid = z["gold"], z["dep"], z["sid"]
    cross = (gold >= 0) & (gold // L != dep // L)
    a, o, s1, z0 = R["4x32"][0], R["once"][0], R["1x128"][0], R["4x0"][0]
    fixed = cross & (a >= 0.8) & (o <= 0.2) & (s1 <= 0.2) & (z0 <= 0.2)
    once_breaks = cross & (z0 >= 0.8) & (a >= 0.8) & (o <= 0.2)
    broken = cross & (a <= 0.2) & (o >= 0.8) & (s1 >= 0.8)
    L_ = ["# Examples: crossing arcs fixed by rounds (EWT test, BiLSTM, chunks of 2, 128 bits)\n",
          __doc__.split("\n\n")[1].replace("\n", " ") + "\n",
          f"Crossing arcs: {cross.sum()}. Fixed by rounds (4 x 32 right in >= 4/5 seeds, once, "
          f"1 x 128 and no messages (4 x 0) right in <= 1/5): {fixed.sum()} ({100 * fixed.mean() / cross.mean():.1f}% of crossing "
          f"arcs). Reverse (once and 1 x 128 right, 4 x 32 wrong): {broken.sum()} "
          f"({100 * broken.mean() / cross.mean():.1f}%). Separate effect, arcs the no-message model and "
          f"4 x 32 get right (>= 4/5) but once gets wrong (<= 1/5): {once_breaks.sum()}.\n",
          "Mean accuracy on crossing arcs over seeds: " + ", ".join(
              f"{k} {100 * R[k][0][cross].mean():.1f}%" for k in RUNS) + ".\n",
          "## Examples (sentences of 6–16 words; chunk boundaries shown as |)\n"]
    idx = np.flatnonzero(fixed)
    shown, rng = 0, np.random.default_rng(0)
    for i in rng.permutation(idx):
        s = sents[int(sid[i])]
        w = s["words"]
        if not 6 <= len(w) <= 16:
            continue
        d, g = int(dep[i]), int(gold[i])
        pr_once = [int(zz["pred"][i]) for zz in R["once"][3]]
        common = max(set(pr_once), key=pr_once.count)
        txt = " | ".join(" ".join(w[j:j + L]) for j in range(0, len(w), L))
        L_ += [f"{shown + 1}. {txt}",
               f"   - dependent **{w[d]}** (word {d + 1}), gold head **{w[g]}** (word {g + 1}), "
               f"{abs(d // L - g // L)} chunk(s) apart; 4 x 32 right in {round(5 * a[i])}/5 seeds; "
               f"once right in {round(5 * o[i])}/5, its most common head **"
               f"{w[common] if common >= 0 else 'ROOT'}**; 1 x 128 right in {round(5 * s1[i])}/5; no messages right in {round(5 * z0[i])}/5; "
               f"full BiLSTM right in {round(5 * R['full'][0][i])}/5.\n"]
        shown += 1
        if shown == 12:
            break
    (ROOT / "REPORT_examples.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
