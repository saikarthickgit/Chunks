"""Part C: "which bank?" word-sense tests on generated sentences (tests 10-13).

A sentence holds an ambiguous word (bank / bat / crane / mouse) and one clue word that decides
its sense. A classifier reads [state at the ambiguous word; note] and predicts the sense.

    python -m bidir.wsd --tests placements swap two_banks long --seeds 0 1 2 3 4
"""
import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .data import ROOT
from .encoders import DESIGNS, Encoder, Head, at

OUT = ROOT / "results" / "wsd"

SENSES = {  # word -> (sense-0 clues, sense-1 clues)
    "bank": (["fish", "river", "shore", "canoe"], ["money", "loan", "teller", "deposit"]),
    "bat": (["cave", "wings", "night", "fruit"], ["ball", "swing", "pitch", "inning"]),
    "crane": (["feathers", "nest", "marsh", "beak"], ["steel", "lift", "cargo", "tower"]),
    "mouse": (["cheese", "tail", "trap", "squeak"], ["click", "cursor", "screen", "laptop"]),
}
FILLER = ("the a an and then so he she they we i you it his her their our my this that some "
          "went saw sat walked stood looked waited stayed talked thought said came left ran "
          "near by at on in to from with after before during under over past around beside "
          "old new big small quiet busy early late long short warm cold bright dark green red "
          "day morning evening week time place side edge corner road town house car door "
          "friend man woman child dog teacher neighbour worker visitor family group").split()
VOCAB = ["<pad>", "<unk>"] + FILLER + list(SENSES) + [c for v in SENSES.values() for s in v for c in s]
WID = {w: i for i, w in enumerate(VOCAB)}

# Seven designs shared by tests 10-13 (cut at the middle).
WSD_DESIGNS = ["full", "fwd", "bwd", "split_none_p0.5", "split_seam_p0.5", "fwd2_none_p0.5",
               "fwd2_seam_p0.5"]


def reads(design, n, b):
    """Positions read by the states the classifier sees for a target at b (0-based)."""
    s = min(max(round(n * 0.5), 1), n - 1)
    full, pre, suf = set(range(n)), set(range(b + 1)), set(range(b, n))
    return {
        "full": full, "fwd": pre, "bwd": suf, "split_seam_p0.5": full, "fwd2_seam_p0.5": full,
        "split_none_p0.5": pre if b < s else suf,
        "fwd2_none_p0.5": pre if b < s else set(range(s, b + 1)),
    }[design]


def sentence(rng, n, items, word=None):
    """items: list of (target_pos, clue_pos, word, sense). Fillers elsewhere."""
    w = [rng.choice(FILLER) for _ in range(n)]
    for b, c, word, sense in items:
        w[b], w[c] = word, rng.choice(SENSES[word][sense])
    return w


# ---------------------------------------------------------------- generators
def gen_placements(rng, k, n=12, fixed=None):
    """Test 10: one 'bank', one clue. fixed=(b, c) pins the placement."""
    out = []
    for _ in range(k):
        b, c = fixed or rng.sample(range(n), 2)
        sense = rng.randrange(2)
        out.append(dict(words=sentence(rng, n, [(b, c, "bank", sense)]), target=b, clue=c,
                        y=sense))
    return out


PLACEMENTS = {  # name -> (bank, clue) in a 12-word sentence cut after word 6
    "P1 bank 1st half, clue before": (2, 0),
    "P2 bank 1st half, clue after (same half)": (1, 4),
    "P3 bank 1st half, clue in 2nd half": (2, 9),
    "P4 bank 2nd half, clue in 1st half": (9, 2),
    "P5 bank 2nd half, clue after": (8, 11),
    "P6 bank 2nd half, clue before (same half)": (10, 7),
}


def gen_two_banks(rng, k, n=16):
    """Test 12: two 'bank's, each sense set by its own nearest clue (distance 1-2)."""
    out = []
    while len(out) < k:
        b1, b2 = sorted(rng.sample(range(n), 2))
        if b2 - b1 < 5:
            continue
        c1 = b1 + rng.choice([-2, -1, 1, 2])
        c2 = b2 + rng.choice([-2, -1, 1, 2])
        if not (0 <= c1 < n and 0 <= c2 < n) or len({b1, b2, c1, c2}) < 4:
            continue
        if abs(c1 - b1) >= abs(c1 - b2) or abs(c2 - b2) >= abs(c2 - b1):
            continue
        s1, s2 = rng.randrange(2), rng.randrange(2)
        w = sentence(rng, n, [(b1, c1, "bank", s1), (b2, c2, "bank", s2)])
        for b, c, y in ((b1, c1, s1), (b2, c2, s2)):
            out.append(dict(words=w, target=b, clue=c, y=y, same=int(s1 == s2)))
    return out[:k]


def gen_long(rng, k, lo=55, hi=70, max_d=45):
    """Test 13: ~63-word sentences, 4 ambiguous words; target clue at distance 1..max_d,
    plus two distractor ambiguous words (other types) with their own nearby clues."""
    out = []
    while len(out) < k:
        n = rng.randint(lo, hi)
        word = rng.choice(list(SENSES))
        b = rng.randrange(n)
        d = rng.randint(1, max_d) * rng.choice([-1, 1])
        c = b + d
        if not 0 <= c < n:
            continue
        used, items = {b, c}, [(b, c, word, rng.randrange(2))]
        for other in rng.sample([w for w in SENSES if w != word], 2):
            for _ in range(50):
                ob = rng.randrange(n)
                oc = ob + rng.choice([-2, -1, 1, 2])
                if 0 <= oc < n and not {ob, oc} & used:
                    used |= {ob, oc}
                    items.append((ob, oc, other, rng.randrange(2)))
                    break
        out.append(dict(words=sentence(rng, n, items), target=b, clue=c, y=items[0][3],
                        word=word, dist=abs(d)))
    return out


# ---------------------------------------------------------------- model
class SenseModel(nn.Module):
    def __init__(self, design, hidden=128, n_words=len(VOCAB)):
        super().__init__()
        kw = dict(DESIGNS[design])
        kw.setdefault("hidden", hidden)
        self.enc = Encoder(n_words, 0, pdim=0, **kw)
        self.head = Head(self.enc.dim + self.enc.note_dim, 2)

    def parts(self, W, n, t):
        H, note = self.enc(W, torch.zeros_like(W), n)
        return at(H, t), note

    def classify(self, h, note):
        return self.head(h if note is None else torch.cat([h, note], -1))

    def forward(self, W, n, t):
        return self.classify(*self.parts(W, n, t))


def tens(exs, dev):
    T = max(len(e["words"]) for e in exs)
    W = torch.zeros(len(exs), T, dtype=torch.long)
    for k, e in enumerate(exs):
        W[k, :len(e["words"])] = torch.tensor(e.get("ids") or [WID[w] for w in e["words"]])
    n = torch.tensor([len(e["words"]) for e in exs])
    t = torch.tensor([e["target"] for e in exs])
    y = torch.tensor([e["y"] for e in exs])
    return W.to(dev), n.to(dev), t.to(dev), y.to(dev)


@torch.no_grad()
def predict(model, exs, dev, bs=512):
    model.eval()
    return np.concatenate([model(*tens(exs[k:k + bs], dev)[:3]).argmax(-1).cpu().numpy()
                           for k in range(0, len(exs), bs)])


def train(design, seed, tr, dv, epochs, lr=1e-3, bs=64, n_words=len(VOCAB)):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SenseModel(design, n_words=n_words).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best, curve = (-1.0, None, -1), []
    ydv = np.array([e["y"] for e in dv])
    for ep in range(epochs):
        model.train()
        idx = list(range(len(tr)))
        rng.shuffle(idx)
        for k in range(0, len(idx), bs):
            W, n, t, y = tens([tr[i] for i in idx[k:k + bs]], dev)
            loss = Fn.cross_entropy(model(W, n, t), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        acc = float((predict(model, dv, dev) == ydv).mean())
        curve.append(acc)
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    return model, dev, {"dev_acc": best[0], "best_epoch": best[2], "dev_curve": curve}


def acc_of(model, exs, dev):
    return float((predict(model, exs, dev) == np.array([e["y"] for e in exs])).mean())


# ---------------------------------------------------------------- tests
def test_placements(seed, epochs=15):
    """Tests 10 and 11."""
    rng = random.Random(100 + seed)
    tr, dv = gen_placements(rng, 20000), gen_placements(rng, 2000)
    tests = {name: gen_placements(rng, 500, fixed=bc) for name, bc in PLACEMENTS.items()}
    rows, swap = [], {}
    for design in WSD_DESIGNS:
        model, dev, info = train(design, seed, tr, dv, epochs)
        for name, exs in tests.items():
            b, c = PLACEMENTS[name]
            rows.append(dict(design=design, placement=name, acc=acc_of(model, exs, dev),
                             predicted_right=c in reads(design, 12, b), **info))
        if design == "split_seam_p0.5":
            swap = swap_test(model, dev, tests)
    return {"placements": rows, "swap": swap}


@torch.no_grad()
def swap_test(model, dev, tests):
    """Test 11: pair each sentence with one of the opposite sense (same placement) and swap
    either the seam note or the state at 'bank'. Report how often the answer flips."""
    model.eval()
    out = {}
    for name, exs in tests.items():
        a = [e for e in exs if e["y"] == 0]
        b = [e for e in exs if e["y"] == 1]
        m = min(len(a), len(b))
        ha, na = model.parts(*tens(a[:m], dev)[:3])
        hb, nb = model.parts(*tens(b[:m], dev)[:3])
        base = model.classify(ha, na).argmax(-1)
        out[name] = {
            "pairs": m,
            "flip_swap_note": float((model.classify(ha, nb).argmax(-1) != base).float().mean()),
            "flip_swap_bank_state": float((model.classify(hb, na).argmax(-1) != base).float().mean()),
        }
    return out


def test_two_banks(seed, epochs=15):
    """Test 12."""
    rng = random.Random(200 + seed)
    tr, dv, te = gen_two_banks(rng, 20000), gen_two_banks(rng, 2000), gen_two_banks(rng, 4000)
    rows = []
    for design in WSD_DESIGNS:
        model, dev, info = train(design, seed, tr, dv, epochs)
        pred = predict(model, te, dev)
        for k, e in enumerate(te):
            # did the target's own state (not the note) read its clue?
            own = e["clue"] in reads(design.replace("seam", "none"), 16, e["target"])
            rows.append(dict(design=design, correct=int(pred[k] == e["y"]), same=e["same"],
                             own_state_read_clue=int(own)))
    return {"two_banks": rows}


def test_long(seed, epochs=30):
    """Test 13."""
    rng = random.Random(300 + seed)
    tr, dv, te = gen_long(rng, 20000), gen_long(rng, 2000), gen_long(rng, 4000)
    rows, summ = [], []
    for design in WSD_DESIGNS:
        model, dev, info = train(design, seed, tr, dv, epochs)
        pred = predict(model, te, dev)
        summ.append(dict(design=design, test_acc=float((pred == [e["y"] for e in te]).mean()),
                         train_acc=acc_of(model, tr[:4000], dev), **info))
        rows += [dict(design=design, dist=e["dist"], correct=int(pred[k] == e["y"]))
                  for k, e in enumerate(te)]
    return {"long": rows, "long_summary": summ}


TESTS = {"placements": test_placements, "two_banks": test_two_banks, "long": test_long}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", default=list(TESTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("example:", " ".join(gen_placements(random.Random(0), 1, fixed=(2, 9))[0]["words"]))
    for name in a.tests:
        for seed in a.seeds:
            path = OUT / f"{name}_seed{seed}.json"
            if path.exists():
                continue
            path.write_text(json.dumps(TESTS[name](seed)))
            print("done", path.name, flush=True)


if __name__ == "__main__":
    main()
