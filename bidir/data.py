"""UD loading and edge-existence pair sets (random / distance-matched / hard negatives)."""
import random
from collections import Counter
from pathlib import Path

import conllu

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAD, UNK = 0, 1


def read_conllu(path):
    sents = []
    with open(path, encoding="utf-8") as f:
        for tl in conllu.parse_incr(f):
            toks = [t for t in tl if isinstance(t["id"], int)]
            if len(toks) < 2:
                continue
            sents.append({
                "words": [t["form"].lower() for t in toks],
                "forms": [t["form"] for t in toks],  # original case, for pretrained tokenizers
                "upos": [t["upos"] for t in toks],
                "heads": [t["head"] - 1 for t in toks],  # 0-based, -1 = root
            })
    return sents


def load_treebank(name="en_ewt"):
    return {s: read_conllu(DATA / f"{name}-ud-{s}.conllu") for s in ("train", "dev", "test")}


class Vocab:
    def __init__(self, train, min_count=2):
        wc = Counter(w for s in train for w in s["words"])
        self.w = {w: i + 2 for i, w in enumerate(sorted(k for k, c in wc.items() if c >= min_count))}
        self.p = {p: i + 1 for i, p in enumerate(sorted({p for s in train for p in s["upos"]}))}

    def encode(self, s):
        return [self.w.get(w, UNK) for w in s["words"]], [self.p.get(p, 0) for p in s["upos"]]


def _linked(s):
    return {(h, d) for d, h in enumerate(s["heads"]) if h >= 0} | \
           {(d, h) for d, h in enumerate(s["heads"]) if h >= 0}


def edge_pairs(sents, neg="random", seed=0):
    """Return list of (sent_idx, i, j, label). Positives are (head, dependent) of non-root arcs.

    neg = random:   equal number of random ordered pairs linked in neither direction
          distance: same signed offset j-i as a positive from the same sentence
          hard:     dependent paired with a wrong head of the gold head's UPOS, nearest to the gold
                    head (fallback: nearest unlinked token) -- a cheap stand-in for the paper's
                    parser-confusable negatives
    """
    rng = random.Random(seed)
    out = []
    for si, s in enumerate(sents):
        n, link = len(s["heads"]), _linked(s)
        pos = [(h, d) for d, h in enumerate(s["heads"]) if h >= 0]
        out += [(si, h, d, 1) for h, d in pos]
        free = [(i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in link]
        if not free:
            continue
        for h, d in pos:
            if neg == "random":
                i, j = rng.choice(free)
            elif neg == "distance":
                o = d - h
                cand = [(i, i + o) for i in range(n) if 0 <= i + o < n and (i, i + o) not in link]
                if not cand:
                    continue
                i, j = rng.choice(cand)
            elif neg == "hard":
                cand = [c for c in range(n) if c != d and (c, d) not in link]
                if not cand:
                    continue
                same = [c for c in cand if s["upos"][c] == s["upos"][h]]
                pool = same or cand
                best = min(abs(c - h) for c in pool)
                i, j = rng.choice([c for c in pool if abs(c - h) == best]), d
            else:
                raise ValueError(neg)
            out.append((si, i, j, 0))
    return out
