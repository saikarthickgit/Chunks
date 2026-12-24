"""Hard "which bank?" suite: many sentence variants + hand-written sentences, accuracy for each.

Rule that defines every gold label (generated and hand-written alike):
  the sense of the target is the sense of the NEAREST clue word for that target's type
  (clues for other ambiguous words are ignored); a "not" one or two words before that clue
  flips it. Ties never occur (rejected by construction, asserted for hand-written sentences).

    python -m bidir.wsd_hard --seeds 0 1 2 3 4 --jobs 5
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from .data import ROOT
from .wsd import FILLER, SENSES, WSD_DESIGNS, predict, train

OUT = ROOT / "results" / "wsd_hard"
WORDS = list(SENSES)
SENSE_NAME = {"bank": ("river", "money"), "bat": ("animal", "sports"),
              "crane": ("bird", "machine"), "mouse": ("animal", "computer")}
CLUE = {w: {c: s for s in (0, 1) for c in SENSES[w][s]} for w in WORDS}

# ---------------------------------------------------------------- hand-written sentences
# (sentence, which occurrence of an ambiguous word is the target (0 = first), variant tag)
HAND = [
    ("he sat on the bank and watched a fish", 0, "single clue"),
    ("she went to the bank to get a loan", 0, "single clue"),
    ("the bat flew out of the cave at night", 0, "two clues, same sense"),
    ("he took a swing with the bat and hit the ball", 0, "two clues, same sense"),
    ("the crane built its nest in the marsh", 0, "two clues, same sense"),
    ("the crane will lift the steel to the top of the tower", 0, "two clues, same sense"),
    ("my mouse ate the cheese", 0, "single clue"),
    ("click the mouse to move the cursor", 0, "two clues, same sense"),
    ("the river was quiet but the bank gave him a loan", 0, "competing clues, nearer wins"),
    ("he got a loan and then walked to the bank by the river", 0, "competing clues, nearer wins"),
    ("with money in his hand he sat on the bank to fish", 0, "competing clues, nearer wins"),
    ("the cave was dark so we used a bat and ball", 0, "competing clues, nearer wins"),
    ("the bank had not one fish", 0, "negation"),
    ("that bank is not for money", 0, "negation"),
    ("the mouse is not a laptop thing", 0, "negation"),
    ("the bank by the river and then the bank with loan", 0, "two same words"),
    ("the bank by the river and then the bank with loan", 1, "two same words"),
    ("the mouse ran to the cheese while the bat sat in the cave", 0, "other-word distractors"),
    ("the mouse ran to the cheese while the bat sat in the cave", 1, "other-word distractors"),
    ("near the steel tower a bat hit the ball by the crane", 1, "other-word distractors"),
    ("bank " + "the day was long and the road was quiet " * 3 + "fish", 0, "edges, far clue"),
    ("money " + "the day was long and the road was quiet " * 3 + "bank", 0, "edges, far clue"),
]


def label(words, t):
    """Gold sense by the rule above; None if the target has no clue; raises on a tie."""
    clues = [(abs(p - t), p) for p, w in enumerate(words) if w in CLUE[words[t]]]
    if not clues:
        return None
    clues.sort()
    if len(clues) > 1 and clues[0][0] == clues[1][0]:
        raise ValueError(f"tie: {' '.join(words)}")
    p = clues[0][1]
    return CLUE[words[t]][words[p]] ^ int("not" in words[max(p - 2, 0):p])


def targets(words):
    return [p for p, w in enumerate(words) if w in SENSES]


EXTRA = sorted({w for s, _, _ in HAND for w in s.split()}
               - set(FILLER) - set(SENSES) - {c for w in WORDS for c in CLUE[w]} - {"not"})
POOL = FILLER + EXTRA  # filler words (no "not": it is placed on purpose)
VOCAB = ["<pad>", "<unk>"] + POOL + ["not"] + WORDS + [c for w in WORDS for c in CLUE[w]]
WID = {w: i for i, w in enumerate(VOCAB)}


# ---------------------------------------------------------------- generators
def build(rng, n, t, word, clues, others=(), negate=(), stray_not=True):
    """clues: [(pos, sense)] for the target's type; others: [(pos, ambiguous word, sense)]
    each with a clue at an adjacent offset; negate: indices of clues to negate."""
    w = [rng.choice(POOL) for _ in range(n)]
    used = {t}
    w[t] = word
    for k, (p, s) in enumerate(clues):
        if not 0 <= p < n or p in used:
            return None
        used.add(p)
        w[p] = rng.choice(SENSES[word][s])
        if k in negate:
            q = p - rng.choice([1, 2])
            if q < 0 or q in used:
                return None
            used.add(q)
            w[q] = "not"
    for p, ow, s in others:
        c = p + rng.choice([-2, -1, 1, 2])
        if not (0 <= p < n and 0 <= c < n) or {p, c} & used:
            return None
        used |= {p, c}
        w[p], w[c] = ow, rng.choice(SENSES[ow][s])
    if stray_not and rng.random() < 0.5:  # a "not" that must NOT matter
        q = rng.randrange(n)
        near_clue = {p for p, _ in clues} & {q + 1, q + 2}
        if q not in used and not near_clue:
            w[q] = "not"
    try:
        y = label(w, t)
    except ValueError:
        return None
    if y is None:
        return None
    flipped = any(k in negate for k in range(len(clues)))
    return dict(words=w, target=t, y=y, word=word, negated=flipped)


def cut(n):
    return min(max(round(n * 0.5), 1), n - 1)


def v_single_short(rng):
    n = rng.randint(10, 14)
    t, c = rng.sample(range(n), 2)
    return build(rng, n, t, rng.choice(WORDS), [(c, rng.randrange(2))])


def v_single_long_far(rng, lo=55, hi=70):
    n = rng.randint(lo, hi)
    t = rng.randrange(n)
    c = t + rng.choice([-1, 1]) * rng.randint(31, 60)
    return build(rng, n, t, rng.choice(WORDS), [(c, rng.randrange(2))])


def v_longer_than_train(rng):
    return v_single_long_far(rng, 90, 110)


def _compete(rng, n, t, near, far, negate=()):
    s = rng.randrange(2)
    return build(rng, n, t, rng.choice(WORDS), [(near, s), (far, 1 - s)], negate=negate)


def v_compete_same_side(rng):
    n, side = rng.randint(15, 40), rng.choice([-1, 1])
    t = rng.randrange(n)
    d1 = rng.randint(1, 10)
    d2 = d1 + rng.randint(2, 12)
    return _compete(rng, n, t, t + side * d1, t + side * d2)


def v_compete_both_sides(rng):
    n, side = rng.randint(15, 40), rng.choice([-1, 1])
    t = rng.randrange(n)
    d1 = rng.randint(1, 10)
    d2 = d1 + rng.randint(1, 12)
    return _compete(rng, n, t, t + side * d1, t - side * d2)


def v_compete_across_cut(rng):
    """Nearer (deciding) clue in the other half; a farther opposite clue in the target's half."""
    n = rng.randint(20, 40)
    s = cut(n)
    t = rng.randrange(n)
    other = range(s, n) if t < s else range(0, s)
    same = range(0, s) if t < s else range(s, n)
    near = rng.choice(list(other))
    far = [p for p in same if abs(p - t) > abs(near - t)]
    if not far:
        return None
    return _compete(rng, n, t, near, rng.choice(far))


def v_negation(rng):
    n = rng.randint(12, 30)
    t, c = rng.sample(range(n), 2)
    return build(rng, n, t, rng.choice(WORDS), [(c, rng.randrange(2))], negate={0})


def v_negation_compete(rng):
    """Held out: the nearer clue is negated, so the answer matches the farther clue."""
    n = rng.randint(15, 40)
    t = rng.randrange(n)
    d1 = rng.randint(3, 10)
    d2 = d1 + rng.randint(2, 12)
    sides = rng.choice([(1, 1), (-1, -1), (1, -1), (-1, 1)])
    return _compete(rng, n, t, t + sides[0] * d1, t + sides[1] * d2, negate={0})


def v_two_same_word(rng):
    n = rng.randint(14, 30)
    word = rng.choice(WORDS)
    a, b = sorted(rng.sample(range(n), 2))
    if b - a < 6:
        return None
    s = rng.randrange(2)
    ca, cb = a + rng.choice([-2, -1, 1, 2]), b + rng.choice([-2, -1, 1, 2])
    pick = rng.randrange(2)
    t, o, ct, co = (a, b, ca, cb) if pick == 0 else (b, a, cb, ca)
    ex = build(rng, n, t, word, [(ct, s), (co, 1 - s)], others=())
    if ex is None or ex["words"][o] in SENSES or o in (ct, co):
        return None
    ex["words"][o] = word
    try:
        if label(ex["words"], t) != s or label(ex["words"], o) != 1 - s:
            return None
    except ValueError:
        return None
    return ex


def v_type_distractors(rng):
    """Other ambiguous words with their own clues, some right next to the target."""
    n = rng.randint(40, 60)
    word = rng.choice(WORDS)
    t = rng.randrange(n)
    c = t + rng.choice([-1, 1]) * rng.randint(5, 25)
    others = [(t + rng.choice([-3, 3]), ow, rng.randrange(2)) for ow in
              rng.sample([w for w in WORDS if w != word], 1)]
    others += [(rng.randrange(n), ow, rng.randrange(2)) for ow in
               rng.sample([w for w in WORDS if w != word], 2)]
    return build(rng, n, t, word, [(c, rng.randrange(2))], others=others)


def v_edges(rng):
    n = rng.randint(40, 60)
    t, c = rng.choice([(0, n - 1), (n - 1, 0)])
    return build(rng, n, t, rng.choice(WORDS), [(c, rng.randrange(2))])


TRAIN_VARIANTS = {
    "single clue, short (10-14 words)": v_single_short,
    "single clue, long, 31+ words away": v_single_long_far,
    "competing clues, same side": v_compete_same_side,
    "competing clues, both sides": v_compete_both_sides,
    "competing clues, deciding one across the cut": v_compete_across_cut,
    "negation of the only clue": v_negation,
    "two same ambiguous words, opposite senses": v_two_same_word,
    "other-word distractors next to the target": v_type_distractors,
    "target and clue at opposite sentence edges": v_edges,
}
HELD_OUT = {  # never seen in training
    "HELD OUT: 90-110 words (train max 70)": v_longer_than_train,
    "HELD OUT: nearer clue negated vs farther clue": v_negation_compete,
}


def sample(rng, fn, k):
    out = []
    while len(out) < k:
        ex = fn(rng)
        if ex is not None:
            ex["ids"] = [WID[w] for w in ex["words"]]
            out.append(ex)
    return out


def hand_examples():
    out = []
    for text, occ, tag in HAND:
        w = text.split()
        t = targets(w)[occ]
        y = label(w, t)
        assert y is not None, text
        out.append(dict(words=w, target=t, y=y, tag=tag, text=text,
                        ids=[WID.get(x, 1) for x in w]))
    return out


# ---------------------------------------------------------------- run
def run_seed(seed, per_variant=4000, n_test=1000, epochs=25):
    path = OUT / f"seed{seed}.json"
    if path.exists():
        return str(path)
    rng = random.Random(500 + seed)
    tr = [e for fn in TRAIN_VARIANTS.values() for e in sample(rng, fn, per_variant)]
    dv = [e for fn in TRAIN_VARIANTS.values() for e in sample(rng, fn, per_variant // 10)]
    tests = {name: sample(rng, fn, n_test) for name, fn in {**TRAIN_VARIANTS, **HELD_OUT}.items()}
    hand = hand_examples()
    res = {"variants": [], "hand": [], "train": []}
    for design in WSD_DESIGNS:
        model, dev, info = train(design, seed, tr, dv, epochs, n_words=len(VOCAB))
        res["train"].append(dict(design=design, **info,
                                 train_acc=float((predict(model, tr[::9], dev) ==
                                                  [e["y"] for e in tr[::9]]).mean())))
        for name, exs in tests.items():
            ok = predict(model, exs, dev) == np.array([e["y"] for e in exs])
            res["variants"].append(dict(design=design, variant=name, acc=float(ok.mean())))
        pred = predict(model, hand, dev)
        res["hand"] += [dict(design=design, k=k, pred=int(p), gold=e["y"])
                        for k, (p, e) in enumerate(zip(pred, hand))]
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    return str(path)


def report():
    runs = [json.loads(f.read_text()) for f in sorted(OUT.glob("seed*.json"))]
    hand = hand_examples()
    D = WSD_DESIGNS
    short = {"full": "full", "fwd": "fwd", "bwd": "bwd", "split_none_p0.5": "split",
             "split_seam_p0.5": "split+seam", "fwd2_none_p0.5": "fwd2",
             "fwd2_seam_p0.5": "fwd2+seam"}
    L = ["# Hard “which bank?” suite", "_Generated by `python -m bidir.wsd_hard --report`._\n",
         f"{len(runs)} seeds. **Rule for every gold label:** the nearest clue word for the "
         "target's type decides its sense (clues for other ambiguous words are ignored); a "
         "“not” one or two words before that clue flips it. All models are trained on a mix of "
         "the nine trained variants; the two HELD OUT variants never appear in training. "
         "Chance = 50%.\n",
         "## Accuracy per sentence variant (1,000 generated sentences each, mean over seeds)\n",
         "| variant | " + " | ".join(short[d] for d in D) + " |", "|---" * (len(D) + 1) + "|"]
    acc = {}
    for r in runs:
        for x in r["variants"]:
            acc.setdefault((x["variant"], x["design"]), []).append(100 * x["acc"])
    for v in {**TRAIN_VARIANTS, **HELD_OUT}:
        L.append(f"| {v} | " + " | ".join(
            f"{np.mean(acc[v, d]):.1f} ({np.std(acc[v, d]):.1f})" for d in D) + " |")
    L += ["\n## Accuracy on each hand-written sentence (% of seeds correct)\n",
          "Target word in **bold**; gold sense from the rule.\n",
          "| # | sentence | variant | gold | " + " | ".join(short[d] for d in D) + " |",
          "|---" * (len(D) + 4) + "|"]
    for k, e in enumerate(hand):
        ok = {d: [x["pred"] == x["gold"] for r in runs for x in r["hand"]
                  if x["k"] == k and x["design"] == d] for d in D}
        w = list(e["words"])
        w[e["target"]] = f"**{w[e['target']]}**"
        txt = " ".join(w)
        if len(w) > 20:
            txt = " ".join(w[:6]) + f" … ({len(w)} words) … " + " ".join(w[-3:])
        gold = SENSE_NAME[e["words"][e["target"]]][e["y"]]
        L.append(f"| {k+1} | {txt} | {e['tag']} | {gold} | " +
                 " | ".join(f"{100*np.mean(ok[d]):.0f}" for d in D) + " |")
    tr = {}
    for r in runs:
        for x in r["train"]:
            tr.setdefault(x["design"], []).append((x["train_acc"], x["dev_acc"]))
    L += ["## Training fit (mean over seeds)\n", "| design | train acc | dev acc |", "|---|---|---|"]
    L += [f"| {short[d]} | {100*np.mean([a for a, _ in tr[d]]):.1f} | "
          f"{100*np.mean([b for _, b in tr[d]]):.1f} |" for d in D]
    (ROOT / "REPORT_hard.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--report", action="store_true", help="only rebuild REPORT_hard.md")
    a = ap.parse_args()
    if not a.report:
        with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
            for p in ex.map(run_seed, a.seeds):
                print("done", p, flush=True)
    report()


if __name__ == "__main__":
    main()
