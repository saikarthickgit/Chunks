"""Cheap analyses on saved BiLSTM rounds models (head selection, EWT) -> REPORT_analysis.md.

A. Rounds to fix (CPU, existing per-pass decoders, seed?_rounds.npz, 3 seeds): for every
   crossing arc, the first pass after which it stays correct ("settles"), by chunk distance
   and arc length; messages (R x 128/R) vs the depth control (R x 0, same passes).
   Every word reads ALL other chunks' messages, so a far chunk is one round away: nothing in
   the design forces more rounds for larger chunk distances.
B. Probes (GPU, saved checkpoints seed?.pt): what each round's bits say about the sending
   chunk. Logistic regression on train-set messages, scored on test messages.
C. Reply test (GPU): every chunk receives another sentence's messages (P0Parser.shuf_eval);
   share of each round's sent bits that change. Round 1 depends on the chunk alone (must be 0).

    python -m bidir.analysis probe       # B + C, caches results/analysis/probe.json
    python -m bidir.analysis report      # A (computed here) + B + C
"""
import argparse
import json

import numpy as np
import torch

from .channel import batches, chunk_ids_np, load
from .data import ROOT
from .rounds import OUT as ROUT, blk, names, plan as rplan

AOUT = ROOT / "results" / "analysis"
CKPT = AOUT / "ckpt"  # 1 x 128 and once retrained with weights saved (rounds runs kept none)
N_BOOT = 2000


# ---------------------------------------------------------------- A. rounds to fix
def settle(ok):
    """ok (P, N) bool for one seed -> first pass (1..P) after which the arc stays correct,
    P + 1 if it is wrong after the last pass."""
    P = ok.shape[0]
    stay = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)  # correct from pass k on
    first = np.where(stay.any(0), stay.argmax(0) + 1, P + 1)
    return first


def boot_mean(x, sid, mk, rng, scale=1.0):
    """Mean of x over mask mk with a 95% sentence-bootstrap interval."""
    u, inv = np.unique(sid[mk], return_inverse=True)
    s = np.bincount(inv, x[mk], len(u))
    n = np.bincount(inv, minlength=len(u))
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), N_BOOT)
    bs = (W @ s) / (W @ n)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{scale * x[mk].mean():.2f} [{scale * lo:.2f}, {scale * hi:.2f}]"


def load_pass(name):
    """Per-seed per-pass correctness (S, P, N) and the test arrays."""
    d = ROUT / "uas" / name
    fs = sorted(d.glob("seed?_rounds.npz"))
    z = np.load(d / "seed0.npz")
    return np.stack([np.load(f)["pred"] == z["gold"] for f in fs]), z


def arc_stats(ok, mk, sid, rng):
    """ok (S, P, N): late fixes = % of ALL arcs in mk that are wrong after pass 1 and correct
    from some later pass to the end (unconditional, so models with different final accuracy
    compare fairly); settles at = mean settle pass over arcs correct at the end."""
    S, P, N = ok.shape
    f = np.stack([settle(ok[s]) for s in range(S)])
    m2, sid2 = np.tile(mk, (S, 1)).ravel(), np.tile(sid, (S, 1)).ravel()
    late = ((f > 1) & (f <= P)).astype(float).ravel()
    fin = (f <= P).ravel()
    return (boot_mean(late, sid2, m2, rng, 100),
            boot_mean(f.ravel()[fin].astype(float), sid2[fin], m2[fin], rng))


def chunk_dist(L, z):
    cfg = blk(L, 0)
    return np.abs(chunk_ids_np(cfg, z["dep"], z["n"]) -
                  chunk_ids_np(cfg, np.maximum(z["gold"], 0), z["n"]))


def section_a(L_, rng):
    L_ += ["\n## A. Rounds to fix a crossing arc (3 seeds)\n",
           "Per-pass decoders on the frozen models (REPORT_rounds.md §2), seeds pooled, 95% "
           "sentence-bootstrap intervals. *Late fixes* = % of all arcs in the row that are wrong "
           "after pass 1 and correct from some later pass to the end (counts every arc, so "
           "messages and depth compare fairly). *Settles at* = mean first pass after which an "
           "arc stays correct, over arcs correct at the end (messages only: it conditions on "
           "being fixed, so it is not comparable across models). Depth = the same passes with "
           "no messages (R × 0).\n",
           "Every word attends to every other chunk's message, so a chunk two or more chunks "
           "away is reached in one round: the design does not force more rounds for longer "
           "chunk distances.\n"]
    for R in (8, 4):
        ps = [k for k in (1, 2, 4, 8) if k <= R]
        L_ += [f"\n### R = {R} ({R} × {128 // R} vs {R} × 0)\n",
               "| blocks of | chunk distance | arcs | error after pass " + " / ".join(map(str, ps)) +
               ", messages | error after pass " + " / ".join(map(str, ps)) + ", depth | "
               "late fixes %, messages | late fixes %, depth | settles at, messages |",
               "|---" * 8 + "|"]
        for L in (2, 4, 8, 16):
            okM, z = load_pass(names(L, R)[0])
            okD, _ = load_pass(names(L, R)[1])
            keep, cd = z["gold"] >= 0, chunk_dist(L, z)
            for lab, mk in (("1", keep & (cd == 1)), ("2", keep & (cd == 2)),
                            ("3", keep & (cd == 3)), ("≥ 4", keep & (cd >= 4))):
                if mk.sum() < 30:
                    continue
                e = lambda ok: " / ".join(f"{100 * (1 - ok[:, k - 1][:, mk].mean()):.1f}" for k in ps)
                lm, sm = arc_stats(okM, mk, z["sid"], rng)
                ld, _ = arc_stats(okD, mk, z["sid"], rng)
                L_.append(f"| {L} | {lab} | {mk.sum()} | {e(okM)} | {e(okD)} | {lm} | {ld} | {sm} |")
    L_ += ["\n### Chunk distance or arc length? Same arcs, four block sizes (R = 8)\n",
           "Only arcs that cross even at blocks of 16 (blocks nest, so they cross at every "
           "block size): the same arcs in every row of a band, fewer chunks apart as blocks "
           "grow. If chunk distance drove the need for rounds, late fixes and settle pass would "
           "fall from blocks of 2 to 16 within a band.\n",
           "| arc length | blocks of | chunk distance (mean) | arcs | error after pass 1 / 8, "
           "messages | late fixes %, messages | late fixes %, depth | settles at, messages |",
           "|---" * 8 + "|"]
    z16 = load_pass(names(16, 8)[0])[1]
    common = (z16["gold"] >= 0) & (chunk_dist(16, z16) >= 1)
    ln = np.abs(z16["dep"] - z16["gold"])
    for lo, hi in ((2, 5), (6, 10), (11, 20), (21, 400)):
        mk = common & (ln >= lo) & (ln <= hi)
        if mk.sum() < 30:
            continue
        for L in (2, 4, 8, 16):
            okM, z = load_pass(names(L, 8)[0])
            okD, _ = load_pass(names(L, 8)[1])
            assert np.array_equal(z["gold"], z16["gold"]) and (chunk_dist(L, z)[mk] >= 1).all()
            lm, sm = arc_stats(okM, mk, z["sid"], rng)
            ld, _ = arc_stats(okD, mk, z["sid"], rng)
            e1, e8 = (100 * (1 - okM[:, k][:, mk].mean()) for k in (0, -1))
            L_.append(f"| {lo}–{hi if hi < 400 else '…'} | {L} | {chunk_dist(L, z)[mk].mean():.1f} | "
                      f"{mk.sum()} | {e1:.1f} / {e8:.1f} | {lm} | {ld} | {sm} |")


# ---------------------------------------------------------------- B + C. probes, replies
PROBE_MODELS = [(L, nm) for L in (2, 4) for nm in
                (f"L{L}o0_d128q1", f"L{L}o0_d128q1_R4once", f"L{L}o0_d32q1_R4", f"L{L}o0_d16q1_R8")]
LABELS = ["out", "in", "left", "right", "root", "upos"]


@torch.no_grad()
def chunk_data(m, d, split):
    """Sent messages per round (list of (N, d)), labels per alive chunk, and, for R > 1, the
    messages sent when every chunk receives another sentence's messages."""
    m.eval()
    M, Ms, lab = [], [], {k: [] for k in LABELS}
    for b in batches(d, split, "uas", 256):
        B, T = b["W"].shape
        m.shuf_eval = False
        m.features(b["W"], b["P"], b["n"])
        cid, alive = m._cid, m._alive
        sent = [x for x in m._msgs]
        M.append([x[alive].cpu().numpy() for x in sent])
        if len(sent) > 1:
            m.shuf_eval = True
            m.features(b["W"], b["P"], b["n"])
            m.shuf_eval = False
            Ms.append([x.roll(-1, 0)[alive].cpu().numpy() for x in m._msgs])  # undo the roll
        C = alive.size(1)
        Y, valid = b["Y"], b["Y"] != -100
        root = valid & (Y == T)
        hc = torch.where(valid & ~root, cid.gather(1, Y.clamp(0, T - 1)), cid)  # head's chunk
        ar = torch.arange(C, device=cid.device)
        own = (cid[..., None] == ar) & valid[..., None]  # (B, T, C): word t is in chunk c
        out = valid & ~root & (hc != cid)
        lab["out"].append((own & out[..., None]).any(1))
        lab["left"].append((own & (out & (hc < cid))[..., None]).any(1))
        lab["right"].append((own & (out & (hc > cid))[..., None]).any(1))
        lab["root"].append((own & root[..., None]).any(1))
        lab["in"].append(((hc[..., None] == ar) & (out & valid)[..., None]).any(1))
        first = b["P"].gather(1, (ar * m.c["L"]).clamp(max=T - 1)[None].expand(B, -1))
        lab["upos"].append(first)
        for k in LABELS:
            lab[k][-1] = lab[k][-1][alive].cpu().numpy()
    M = [np.concatenate([x[r] for x in M]) for r in range(len(M[0]))]
    Ms = [np.concatenate([x[r] for x in Ms]) for r in range(len(Ms[0]))] if Ms else None
    return M, Ms, {k: np.concatenate(v).astype(int) for k, v in lab.items()}


def probe_scores(Xtr, ytr, Xte, yte, binary):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    if len(ytr) > 40000:  # subsample train chunks (fixed seed) to keep the fits fast
        i = np.random.default_rng(0).choice(len(ytr), 40000, replace=False)
        Xtr, ytr = Xtr[i], ytr[i]
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
    if binary:
        return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    return float((clf.predict(Xte) == yte).mean())


def probe():
    from .p0 import P0Parser
    AOUT.mkdir(parents=True, exist_ok=True)
    path = AOUT / "probe.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    d, P = load("uas"), rplan()
    for L, nm in PROBE_MODELS:
        c = P[nm]
        for f in sorted(ROUT.joinpath("uas", nm).glob("seed?.pt")) or \
                sorted(CKPT.joinpath("uas", nm).glob("seed?.pt")):
            key = f"{nm}/{f.stem}"
            if key in res:
                continue
            m = P0Parser(d["n_words"], d["n_upos"], c, "uas").cuda()
            m.load_state_dict(torch.load(f))
            Mtr, _, ytr = chunk_data(m, d, "train")
            Mte, Mte_s, yte = chunk_data(m, d, "test")
            r = dict(L=L, rounds=len(Mte), n_test=len(yte["out"]),
                     base={k: float(np.bincount(yte[k]).max() / len(yte[k])) for k in LABELS})
            sets = [(f"round {k + 1}", [k]) for k in range(len(Mte))] + \
                   ([("all rounds", list(range(len(Mte))))] if len(Mte) > 1 else [])
            for lab_, ks in sets:
                Xtr = np.concatenate([Mtr[k] for k in ks], 1) > 0
                Xte = np.concatenate([Mte[k] for k in ks], 1) > 0
                r[lab_] = {k: probe_scores(Xtr, ytr[k], Xte, yte[k], k != "upos")
                           for k in LABELS}
            if Mte_s is not None:
                r["flip"] = [float(((a > 0) != (b > 0)).mean()) for a, b in zip(Mte, Mte_s)]
                assert r["flip"][0] == 0.0, "round-1 bits must not depend on received messages"
            res[key] = r
            path.write_text(json.dumps(res, indent=1))
            print(key, {k: v for k, v in r.items() if k in ("flip", "all rounds", "round 1")},
                  flush=True)
            del m
            torch.cuda.empty_cache()
    return res


def section_bc(L_):
    path = AOUT / "probe.json"
    if not path.exists():
        L_ += ["\n## B. Probes: not run (`python -m bidir.analysis probe`)\n"]
        return
    res = json.loads(path.read_text())
    lab_name = {"out": "has a word whose head is outside", "in": "is head of an outside word",
                "left": "has an outside head to the left", "right": "… to the right",
                "root": "holds the root", "upos": "UPOS of first word (accuracy)"}
    L_ += ["\n## B. What the bits say about the sending chunk (linear probes)\n",
           "Logistic regression on a chunk's sign bits (train-set chunks) predicting a property "
           "of that chunk (test-set chunks); ROC AUC for yes/no properties (0.5 = chance), "
           "accuracy for UPOS (majority baseline in brackets). Mean over seeds (seeds column; 1 × 128 and once are retrained copies with weights saved, results/analysis/ckpt, test UAS within 0.3 of the reported seeds).\n"]
    for L in (2, 4):
        models = [(nm, lab) for nm, lab in ((f"L{L}o0_d128q1", "1 × 128"),
                                            (f"L{L}o0_d128q1_R4once", "4 passes, 128 once"),
                                            (f"L{L}o0_d32q1_R4", "4 × 32"),
                                            (f"L{L}o0_d16q1_R8", "8 × 16"))]
        L_ += [f"\n### Blocks of {L}\n",
               "| model | bits probed | seeds | " + " | ".join(lab_name[k] for k in LABELS) + " |",
               "|---" * (3 + len(LABELS)) + "|"]
        for nm, mlab in models:
            rs = [v for k, v in res.items() if k.split("/")[0] == nm]
            if not rs:
                continue
            for s in [k for k in rs[0] if k.startswith("round ") or k == "all rounds"]:
                if s.startswith("round ") and rs[0]["rounds"] > 4 and s not in (
                        "round 1", "round 2", f"round {rs[0]['rounds']}"):
                    continue
                cells = []
                for k in LABELS:
                    v = np.mean([r[s][k] for r in rs])
                    cells.append(f"{v:.3f}" + (f" ({np.mean([r['base'][k] for r in rs]):.3f})"
                                               if k == "upos" else ""))
                L_.append(f"| {mlab} | {s} | {len(rs)} | " + " | ".join(cells) + " |")
    L_ += ["\n## C. Do later rounds reply? (bits that change when a chunk receives another "
           "sentence's messages)\n",
           "% of each round's sent bits that differ when every chunk receives another sentence's "
           "messages instead of its own (same weights, test set). Round 1 is computed from the "
           "chunk alone, so 0 there is a check. Mean [min, max] over seeds.\n",
           "| blocks of | model | " + " | ".join(f"round {k}" for k in range(1, 9)) + " |",
           "|---" * 10 + "|"]
    for L in (2, 4):
        for nm, mlab in ((f"L{L}o0_d32q1_R4", "4 × 32"), (f"L{L}o0_d16q1_R8", "8 × 16")):
            rs = [v["flip"] for k, v in res.items() if k.split("/")[0] == nm and "flip" in v]
            if not rs:
                continue
            a = 100 * np.array(rs)
            cells = [f"{a[:, k].mean():.1f} [{a[:, k].min():.1f}, {a[:, k].max():.1f}]"
                     for k in range(a.shape[1])] + ["–"] * (8 - a.shape[1])
            L_.append(f"| {L} | {mlab} | " + " | ".join(cells) + " |")


# ---------------------------------------------------------------- D. crossings on the head path
def path_crossings(z, L):
    """For every word: number of arcs on its head path (word -> head -> ... -> root) that cross a
    chunk boundary at blocks of L. The pointer-chasing analogue: how many times following the
    chain of heads changes chunk."""
    cfg = blk(L, 0)
    out, depth = np.zeros(len(z["gold"]), int), np.zeros(len(z["gold"]), int)
    sid = z["sid"]
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[starts[1:], len(sid)]
    for a, b in zip(starts, ends):
        head = {int(t): int(h) for t, h in zip(z["dep"][a:b], z["gold"][a:b])}
        n = int(z["n"][a])
        cid = lambda t: int(chunk_ids_np(cfg, np.array([t]), np.array([n]))[0])
        for i, t in enumerate(z["dep"][a:b]):
            c, u, seen = 0, int(t), 0
            while head.get(u, -1) >= 0 and seen <= n:
                h = head[u]
                c += cid(u) != cid(h)
                u, seen = h, seen + 1
            out[a + i], depth[a + i] = c, seen
    return out, depth


def ols_ci(X, y, sid, rng, names):
    """OLS with a sentence-bootstrap 95% CI per coefficient (rows = arcs)."""
    X = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u, inv = np.unique(sid, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(u))]
    bs = []
    for _ in range(500):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(u), len(u))])
        bs.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0])
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], 0)
    return [f"{nm}: {100 * b:+.2f} [{100 * l:+.2f}, {100 * h:+.2f}]"
            for nm, b, l, h in zip(["const"] + names, beta, lo, hi)][1:]


def section_d(L_, rng):
    L_ += ["\n## D. Chunk crossings on the head path (R = 8 and R = 4, 3 seeds)\n",
           "For a crossing arc, *path crossings* = number of arcs on the dependent's head path "
           "(dependent → head → … → root) that cross a chunk boundary (at least 1, its own arc). "
           "Pointer chasing predicts that following a chain across chunks needs one round per "
           "change of chunk, so arcs with more path crossings should need more rounds, beyond arc "
           "length. Late fixes as in section A (messages and depth); *message share* = late fixes "
           "with messages − with depth.\n"]
    for R in (8, 4):
        L_ += [f"\n### R = {R}\n",
               "| blocks of | arc length | path crossings | arcs | error after pass 1 / last, "
               "messages | late fixes %, messages | late fixes %, depth | settles at, messages |",
               "|---" * 8 + "|"]
        reg = []
        for L in (2, 4):
            okM, z = load_pass(names(L, R)[0])
            okD, _ = load_pass(names(L, R)[1])
            pc, tdep = path_crossings(z, L)
            keep = (z["gold"] >= 0) & (chunk_dist(L, z) >= 1)
            ln = np.abs(z["dep"] - z["gold"])
            for lo, hi in ((2, 5), (6, 400)):
                for lab, m in (("1", pc == 1), ("2", pc == 2), ("3", pc == 3), ("≥ 4", pc >= 4)):
                    mk = keep & m & (ln >= lo) & (ln <= hi)
                    if mk.sum() < 30:
                        continue
                    lm, sm = arc_stats(okM, mk, z["sid"], rng)
                    ld, _ = arc_stats(okD, mk, z["sid"], rng)
                    e1, e8 = (100 * (1 - okM[:, k][:, mk].mean()) for k in (0, -1))
                    L_.append(f"| {L} | {lo}–{hi if hi < 400 else '…'} | {lab} | {mk.sum()} | "
                              f"{e1:.1f} / {e8:.1f} | {lm} | {ld} | {sm} |")
            # regression on arcs: late fix (seed-averaged) ~ path crossings + log length + distance
            S, P, N = okM.shape
            late = lambda ok: np.mean([(lambda f: (f > 1) & (f <= P))(settle(ok[s]))
                                       for s in range(S)], 0)
            idx = np.flatnonzero(keep)
            full = np.column_stack([np.minimum(pc[idx], 6), np.log(ln[idx]),
                                    np.minimum(chunk_dist(L, z)[idx], 8), np.minimum(tdep[idx], 10),
                                    np.log(z["n"][idx])])
            nm = ["path crossings", "log arc length", "chunk distance", "tree depth",
                  "log sentence length"]
            for spec, k in (("without depth controls", 3), ("with tree depth and sentence length", 5)):
                X = full[:, :k]
                reg.append(f"- Blocks of {L}, {spec}, messages: " +
                           "; ".join(ols_ci(X, late(okM)[idx], z["sid"][idx], rng, nm[:k])))
                reg.append(f"- Blocks of {L}, {spec}, depth: " +
                           "; ".join(ols_ci(X, late(okD)[idx], z["sid"][idx], rng, nm[:k])))
                reg.append(f"- Blocks of {L}, {spec}, messages − depth: " + "; ".join(
                    ols_ci(X, (late(okM) - late(okD))[idx], z["sid"][idx], rng, nm[:k])))
        L_ += [f"\nRegression over crossing arcs (R = {R}): late-fix probability (seed-averaged, ×100) "
               "on path crossings (capped at 6), log arc length, chunk distance (capped at 8), tree depth "
               "of the dependent (arcs to the root, capped at 10) and log sentence length; "
               "coefficients with 95% sentence-bootstrap CIs.\n"] + reg


def report():
    rng = np.random.default_rng(0)
    L_ = ["# Cheap analyses: rounds to fix, probes, replies (BiLSTM, head selection, EWT)\n",
          "Generated by `python -m bidir.analysis report` from saved models and per-pass "
          "decoders; no new training."]
    section_a(L_, rng)
    section_bc(L_)
    section_d(L_, rng)
    (ROOT / "REPORT_analysis.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def retrain(threads):
    """1 x 128 and 4 passes, 128 once at blocks of 2 and 4, seeds 0-2, weights saved."""
    from concurrent.futures import ThreadPoolExecutor
    from .channel import run
    P = rplan()
    jobs = [(nm, s) for L, nm in PROBE_MODELS if "d128" in nm for s in (0, 1, 2)]
    f = lambda j: (j, run("uas", j[0], j[1], out=CKPT, cfg=P[j[0]], save=True))
    with ThreadPoolExecutor(threads) as ex:
        for j, r in ex.map(f, jobs):
            print(j, r, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["retrain", "probe", "report"])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    {"retrain": lambda: retrain(a.threads), "probe": probe, "report": report}[a.stage]()


if __name__ == "__main__":
    main()
