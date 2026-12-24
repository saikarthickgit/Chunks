"""Pointer chasing v2: a round threshold the bits cannot buy back (POINTER_V2_SPEC.md).

Two chunks. A holds f_A: [n] -> [n] (token i = f_A(i)), the start v0 and the hop count k;
B holds f_B. v1 = f_A(v0), v2 = f_B(v1), v3 = f_A(v2), ... The answer v_k is read from chunk A's
first token only, so nothing about B reaches the output except the message bits.

Chunked model: one transformer (shared weights, role embeddings) runs inside each chunk, 8 layers
in R blocks of 8/R layers. After block r each chunk's first token sends b sign bits; the other
chunk adds them (linear map) to its first token. Exchange R comes after the last block, so B's
last message reaches A's readout. Hand-off timing: v_j is computed in block j (at A for odd j,
at B for even j) from the pointer received in exchange j - 1, so R >= k blocks are needed, and
with R < k a chunk would have to send about its whole table (n log2 n = 160 bits at n = 32).
Predicted threshold R*(k) = k (with b >= log2 n); the grid R in {1, 2, 4, 8} gives 1, 2, 4, 4.
Controls: "once" (R blocks, all R*b bits in exchange 1), "zero" (R blocks, no bits). Reference:
one transformer over A and B together at depth 2, 3, 4, 8 (the log2 k curve of Sanford et al.).

Training data are drawn fresh every step; a curriculum adds hop count k + 1 once dev accuracy at
the current largest k reaches 0.9.

    python -m bidir.pointer2 time                 # one short run, prints steps/s
    python -m bidir.pointer2 train --threads 3
    python -m bidir.pointer2 report               # -> REPORT_pointer2.md
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Quant
from .data import ROOT

# P2_N / P2_KMAX select the variant; the default (32, 4) is the pilot.
N, KMAX = int(os.environ.get("P2_N", 32)), int(os.environ.get("P2_KMAX", 4))
LAYERS, D = 8, 128
TAG = "" if (N, KMAX) == (32, 4) else f"_n{N}_k{KMAX}"
# P2_OUTSUF: separate output folder (e.g. "_long" for the 100k-step table-loss reruns, E6).
OUTSUF = os.environ.get("P2_OUTSUF", "")
OUT = ROOT / "results" / f"pointer2{TAG}{OUTSUF}"
LOGN = int(math.log2(N))
SEEDS = [int(s) for s in os.environ.get("P2_SEEDS", "0,1").split(",")]


# ---------------------------------------------------------------- task
def sample(bs, ks, gen, device="cuda"):
    """f_A, f_B (bs, N) random functions, v0, k (bs,) with k drawn from ks, answer v_k."""
    fA = torch.randint(0, N, (bs, N), generator=gen, device=device)
    fB = torch.randint(0, N, (bs, N), generator=gen, device=device)
    v0 = torch.randint(0, N, (bs,), generator=gen, device=device)
    k = torch.tensor(ks, device=device)[torch.randint(0, len(ks), (bs,), generator=gen,
                                                      device=device)]
    v, ar = v0.clone(), torch.arange(bs, device=device)
    for j in range(1, max(ks) + 1):
        nxt = torch.where(torch.tensor(j % 2 == 1, device=device), fA[ar, v], fB[ar, v])
        v = torch.where(k >= j, nxt, v)
    return fA, fB, v0, k, v


def protocol_ok(R, b, k, once=False):
    """Hand-coded protocol under the model's timing: can A know v_k after R blocks with b bits
    per exchange? Pointers cross only whole (b >= log2 N). If one exchange carries the whole
    table (N log2 N bits), A can finish any k locally in the later blocks."""
    if k == 1:
        return R >= 1
    if (R * b if once else b) >= N * LOGN and R >= 2:
        return True
    if once or b < LOGN:
        return False
    return R >= k  # v_j computed in block j from exchange j - 1; even k also needs exchange k


# ---------------------------------------------------------------- model
class Pointer2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.val = nn.Embedding(N, D)
        self.pos = nn.Embedding(N + 1, D)
        self.role = nn.Embedding(4, D)  # A token, B token, A first token, B first token
        self.hop = nn.Embedding(KMAX + 1, D)
        depth = c.get("depth", LAYERS)
        if c.get("tie"):  # one block of 8/R layers, reused in every round
            depth = LAYERS // c["R"]
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(D, 4, 4 * D, 0.0, batch_first=True,
                                                               norm_first=True)
                                    for _ in range(depth))
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D, N)
        if c["kind"] == "chunk":
            R, b = c["R"], c["b"]
            n_ex = 1 if c.get("once") else R
            bits = R * b if c.get("once") else b
            self.send = nn.ModuleList(Quant(D, bits, 1) for _ in range(n_ex if b else 0))
            self.recv = nn.ModuleList(nn.Linear(bits, D) for _ in range(n_ex if b else 0))
            if c.get("tab"):  # check: can one exchange carry the other side's whole table?
                self.tab = nn.Linear(bits, N * N)
            if c.get("aux"):  # diagnostic: decode v_r from the message of the side computing it
                self.aux = nn.ModuleList(nn.Linear(bits, N) for _ in range(n_ex))

    def embed(self, f, first, role):
        bs = f.size(0)
        pos = torch.arange(1, N + 1, device=f.device)
        tok = self.val(f) + self.pos(pos)[None] + self.role.weight[role][None, None]
        return torch.cat([first[:, None], tok], 1)

    def forward(self, fA, fB, v0, k):
        c, bs = self.c, fA.size(0)
        firstA = self.val(v0) + self.hop(k) + self.role.weight[2] + self.pos.weight[0]
        firstB = self.role.weight[3].expand(bs, -1) + self.pos.weight[0]
        xA, xB = self.embed(fA, firstA, 0), self.embed(fB, firstB, 1)
        if c["kind"] == "full":
            x = torch.cat([xA, xB], 1)
            for layer in self.layers:
                x = layer(x)
            return self.out(self.norm(x[:, 0]))
        R = c["R"]
        per = LAYERS // R
        self.sent, self.aux_logits = [], []
        blocks = [self.layers if c.get("tie") else self.layers[r * per:(r + 1) * per]
                  for r in range(R)]
        for r in range(R):
            for layer in blocks[r]:
                xA, xB = layer(xA), layer(xB)
            if c["b"] and (r == 0 or not c.get("once")):
                j = 0 if c.get("once") else r
                mA, mB = self.send[j](xA[:, 0]), self.send[j](xB[:, 0])
                self.sent += [mA, mB]
                if c.get("tab") and r == 0:  # B's message -> f_B, A's message -> f_A
                    self.tab_logits = [self.tab(mB).view(bs, N, N), self.tab(mA).view(bs, N, N)]
                if c.get("aux"):  # exchange r + 1 carries v_{r+1}: from A if odd, from B if even
                    self.aux_logits.append(self.aux[j](mA if r % 2 == 0 else mB))
                xA = torch.cat([xA[:, :1] + self.recv[j](mB)[:, None], xA[:, 1:]], 1)
                xB = torch.cat([xB[:, :1] + self.recv[j](mA)[:, None], xB[:, 1:]], 1)
                assert xA.shape == (bs, N + 1, D)
        return self.out(self.norm(xA[:, 0]))


# ---------------------------------------------------------------- configs
def name(c):
    if c["kind"] == "full":
        return f"full_d{c['depth']}"
    return (f"R{c['R']}_b{c['b']}" + ("_once" if c.get("once") else "") +
            ("_tie" if c.get("tie") else "") + ("_aux" if c.get("aux") else "") + ("_tab" if c.get("tab") else ""))


def plan_fix():
    """Diagnostic after the pilot (k = 4 never learned at R >= 4): weights tied across rounds,
    so the lookup learned for k <= 3 is the same computation in round 4; and an auxiliary loss
    on the message pointers (teaches the protocol: learnability, not emergence)."""
    C = [dict(kind="chunk", R=R, b=LOGN, tie=True) for R in (4, 8)]
    C += [dict(kind="chunk", R=4, b=LOGN, aux=True), dict(kind="chunk", R=4, b=LOGN, once=True, tie=True)]
    return {name(c): c for c in C}


def plan_big_k():
    """n = 16, k up to KMAX: rounds R in {2, 4, 8} at b = log2 n, matched-bits once controls,
    zero-bit control, aux-loss R = 8 (learnability), full model at depth 2, 3, 4, 8."""
    C = [dict(kind="full", depth=d) for d in (2, 3, 4, 8)]
    for R in (2, 4, 8):
        C.append(dict(kind="chunk", R=R, b=LOGN))
    C += [dict(kind="chunk", R=R, b=LOGN, once=True) for R in (4, 8)]
    C += [dict(kind="chunk", R=8, b=0), dict(kind="chunk", R=8, b=LOGN, aux=True)]
    return {name(c): c for c in C}


def plan_sweep():
    """Rounds-vs-bits trade-off (added 2026-11-18): bits per exchange swept up to and past the
    table size (N log2 N = 64 at n = 16). Communication complexity: one exchange needs about
    the whole table, R >= k exchanges need only log2 n each. Same 8 layers everywhere."""
    C = [dict(kind="chunk", R=8, b=b, once=True) for b in (2, 8, 16, 32)]   # 16..256 bits once
    C += [dict(kind="chunk", R=2, b=b) for b in (8, 16, 32, 64)]
    C += [dict(kind="chunk", R=4, b=b) for b in (8, 16, 32)]
    return {name(c): c for c in C}


def plan_sweep2():
    """Closes the §15 caveats: R = 8 at 8 bits per round (is largest k = R at R = 8 too?), and a
    table loss on one exchange of 64 / 128 / 256 bits (is sending the table representable and
    learnable when taught, so 'not learned' means 'not found'?)."""
    C = [dict(kind="chunk", R=8, b=8)]
    C += [dict(kind="chunk", R=8, b=b, once=True, tab=True) for b in (8, 16, 32)]
    return {name(c): c for c in C}


def plan_e2():
    """E2 (RESPONSE_TO_REVIEW.md): more seeds for the configs the paper's pointer claims rest on."""
    allp = {**plan_big_k(), **plan_sweep(), **plan_sweep2()}
    return {nm: allp[nm] for nm in ("R2_b8", "R4_b8", "R8_b8", "R8_b8_once", "R8_b32_once",
                                    "full_d3")}


def plan_tablong():
    """E6: the table-loss runs of plan_sweep2 trained longer (still improving at 30k)."""
    return {nm: c for nm, c in plan_sweep2().items() if c.get("tab")}


def plan_plainlong():
    """E7: the same one-exchange configs WITHOUT the table loss at 100k steps, so taught and
    untaught runs are compared at equal training length."""
    return {nm: c for nm, c in {**plan_sweep(), **plan_sweep2()}.items()
            if nm in ("R8_b8_once", "R8_b16_once", "R8_b32_once")}


def chain(fA, fB, v0, R):
    """v_1 .. v_R for every example, whatever its k."""
    ar, v, out = torch.arange(fA.size(0), device=fA.device), v0, []
    for j in range(1, R + 1):
        v = (fA if j % 2 else fB)[ar, v]
        out.append(v)
    return out


def plan():
    if TAG:
        return plan_big_k()
    C = [dict(kind="full", depth=d) for d in (2, 4, 8)]
    for b in (LOGN,):  # pilot: b = log2 n only (b = 8 and depth 3 after the pilot)
        for R in (1, 2, 4, 8):
            C.append(dict(kind="chunk", R=R, b=b))
            if R > 1:
                C.append(dict(kind="chunk", R=R, b=b, once=True))
    C += [dict(kind="chunk", R=R, b=0) for R in (1, 4)]
    return {name(c): c for c in C}


# ---------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, seed, n_per_k=2000):
    model.eval()
    gen = torch.Generator(device="cuda").manual_seed(10_000 + seed)
    acc = {}
    for k in range(1, KMAX + 1):
        fA, fB, v0, kk, y = sample(n_per_k, [k], gen)
        acc[k] = float((model(fA, fB, v0, kk).argmax(-1) == y).float().mean())
    model.train()
    return acc


def run(nm, seed, c, steps=20_000, bs=512, lr=3e-4, eval_every=1000):
    path = OUT / nm / f"seed{seed}.json"
    if path.exists():
        return "cached"
    torch.manual_seed(seed)
    model = Pointer2(c).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kcur, curriculum, hist, t0 = 2, [], [], time.time()
    for step in range(1, steps + 1):
        fA, fB, v0, k, y = sample(bs, list(range(1, kcur + 1)), gen)
        loss = Fn.cross_entropy(model(fA, fB, v0, k), y)
        if c.get("aux"):
            loss = loss + sum(Fn.cross_entropy(lg, t) for lg, t in
                              zip(model.aux_logits, chain(fA, fB, v0, len(model.aux_logits))))
        if c.get("tab"):
            loss = loss + sum(Fn.cross_entropy(lg.reshape(-1, N), t.reshape(-1))
                              for lg, t in zip(model.tab_logits, (fB, fA)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0:
            dev = evaluate(model, seed + 100, 500)
            hist.append(dict(step=step, loss=float(loss), dev=dev, kcur=kcur))
            if kcur < KMAX and dev[kcur] >= 0.9:
                kcur += 1
                curriculum.append(step)
            if kcur == KMAX and min(dev.values()) >= 0.99:
                break
    test = evaluate(model, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(name=nm, cfg=c, seed=seed, test_acc=test, steps=step,
                                    kmax_reached=kcur, curriculum=curriculum, history=hist,
                                    seconds=time.time() - t0,
                                    params=sum(p.numel() for p in model.parameters()))))
    return " ".join(f"k{k}:{a:.3f}" for k, a in test.items()) + f" kmax {kcur} {time.time() - t0:.0f}s"


# ---------------------------------------------------------------- report
def report():
    P = plan()
    rows, L_ = {}, ["# Pointer chasing v2: rounds across a bit cut vs depth inside one model\n",
                    f"n = {N} (pointer = {LOGN} bits, table = {N * LOGN} bits), hops k = 1–{KMAX} "
                    "mixed with a curriculum, answer read from chunk A only. Test accuracy % "
                    f"(chance {100 / N:.1f}%), mean over seeds [min, max]. Predicted threshold for "
                    "the chunked model: R ≥ k (b ≥ log2 n); in the grid the smallest such R is " +
                    ", ".join(str(min(r for r in (1, 2, 4, 8) if r >= k)) for k in range(1, KMAX + 1)) +
                    f" for k = 1–{KMAX}. "
                    "*once* = all R·b bits in exchange 1; *b = 0* = no messages. Code: "
                    "`bidir/pointer2.py`.\n",
                    "| model | seeds | " + " | ".join(f"k = {k}" for k in range(1, KMAX + 1)) +
                    " | largest k reached by the curriculum | steps |", "|---" * (KMAX + 4) + "|"]
    for nm, c in ({**P, **plan_fix()} if not TAG else {**P, **plan_sweep(), **plan_sweep2()}).items():
        js = [json.loads(f.read_text()) for f in sorted((OUT / nm).glob("seed*.json"))]
        if not js:
            continue
        cells = []
        for k in range(1, KMAX + 1):
            a = 100 * np.array([j["test_acc"][str(k)] for j in js])
            mark = "" if c["kind"] == "full" else (" ✓" if protocol_ok(c["R"], c["b"], k,
                                                                         c.get("once")) else "")
            cells.append(f"{a.mean():.1f} [{a.min():.1f}, {a.max():.1f}]{mark}")
        L_.append(f"| {nm} | {len(js)} | " + " | ".join(cells) +
                  f" | {', '.join(str(j['kmax_reached']) for j in js)} | "
                  f"{', '.join(str(j['steps']) for j in js)} |")
    L_.append(f"\n✓ = the hand-coded protocol solves this cell (R ≥ k with b ≥ log2 n, or one "
              f"exchange of at least the table, {N * LOGN} bits).")
    (ROOT / f"REPORT_pointer2{TAG}{OUTSUF}.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["time", "train", "fix", "sweep", "sweep2", "e2", "tablong", "plainlong", "report"])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20_000)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    P = plan()
    if a.stage == "time":
        c = P[f"R4_b{LOGN}"]
        m = Pointer2(c).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        gen = torch.Generator(device="cuda").manual_seed(0)
        for i in range(220):
            if i == 20:
                torch.cuda.synchronize()
                t0 = time.time()
            fA, fB, v0, k, y = sample(512, [1, 2, 3, 4], gen)
            loss = Fn.cross_entropy(m(fA, fB, v0, k), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        print(f"{200 / (time.time() - t0):.1f} steps/s (R4, bs 512)")
        return
    if a.stage == "fix":
        P = plan_fix()
    if a.stage == "sweep":
        P = plan_sweep()
    if a.stage == "sweep2":
        P = plan_sweep2()
    if a.stage == "e2":
        P = plan_e2()
    if a.stage == "tablong":
        P = plan_tablong()
    if a.stage == "plainlong":
        P = plan_plainlong()
    jobs = [(nm, s) for s in SEEDS for nm in P]
    f = lambda j: (j, run(j[0], j[1], P[j[0]], steps=a.steps))
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{i}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
