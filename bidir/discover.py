"""E11: why does training miss the one-exchange solution of pointer chasing? (n = P2_N, default 16)

Observation: untaught one-exchange models score about 19% at k = 2 for 16-256 bits. A sender that
transmits only the most frequent value of its table scores E[max count]/n = 19.23% at n = 16.
Every run here logs, at k = 2 and with one exchange only: accuracy, the share of predictions that are
a most frequent value of f_B ("mode"), and how often the answer changes when only v0 changes
("sens"; 0 = the answer ignores the query).

Same task, model, optimiser and curriculum as pointer2.py; both chunks run in one batch (same maths).
    python -m bidir.discover one <arm> <seed> <steps>
    python -m bidir.discover sweep <steps> <procs> <seeds> <arm,arm,...>
"""
import json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("P2_N", "16"), os.environ.setdefault("P2_KMAX", "6")
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Quant
from .data import ROOT
from .pointer2 import KMAX, LAYERS, LOGN, N, D, sample

OUT = ROOT / "results" / f"discover_n{N}"
B2 = 2 * N * LOGN  # default budget: twice the table (128 bits at n = 16)
ARMS = {
    "base": dict(R=8, bits=B2),                    # the paper's one-exchange model
    "deep": dict(R=2, bits=B2),                    # 4 layers before sending instead of 1
    "float": dict(R=8, bits=B2, q=0),              # same width, real numbers, no sign rounding
    "bc": dict(R=8, bits=B2, bc=True),             # message added to every receiver token
    "deepbc": dict(R=2, bits=B2, bc=True),
    "mq": dict(R=8, bits=B2, mq=16),               # 16 queries per table, same batch size
    "tab": dict(R=8, bits=B2, tab=True),           # table loss throughout
    "tabdrop": dict(R=8, bits=B2, tab=True, drop=0.95),   # table loss off once dev k=2 >= 95%
    "scaf": dict(R=8, bits=B2, scaf=(5000, 20000)),       # later rounds of 16 bits, faded out
}


class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.val, self.pos = nn.Embedding(N, D), nn.Embedding(N + 1, D)
        self.role, self.hop = nn.Embedding(4, D), nn.Embedding(KMAX + 1, D)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            D, 4, 4 * D, 0.0, batch_first=True, norm_first=True) for _ in range(LAYERS))
        self.norm, self.out = nn.LayerNorm(D), nn.Linear(D, N)
        self.send, self.recv = Quant(D, c["bits"], c.get("q", 1)), nn.Linear(c["bits"], D)
        if c.get("tab"):
            self.tab = nn.Linear(c["bits"], N * N)
        if c.get("scaf"):
            self.send2 = nn.ModuleList(Quant(D, 16, 1) for _ in range(c["R"] - 1))
            self.recv2 = nn.ModuleList(nn.Linear(16, D) for _ in range(c["R"] - 1))

    def forward(self, fA, fB, v0, k, keep=None):
        c, bs = self.c, fA.size(0)
        a = self.val(v0) + self.hop(k) + self.role.weight[2] + self.pos.weight[0]
        b = (self.role.weight[3] + self.pos.weight[0]).expand(bs, -1)
        tok = self.val(torch.cat([fA, fB])) + self.pos.weight[1:][None]
        tok = tok + torch.cat([self.role.weight[0].expand(bs, 1, -1),
                               self.role.weight[1].expand(bs, 1, -1)])
        x = torch.cat([torch.cat([a, b])[:, None], tok], 1)        # (2 bs, N + 1, D): A then B
        per = LAYERS // c["R"]
        for r in range(c["R"]):
            for layer in self.layers[r * per:(r + 1) * per]:
                x = layer(x)
            if r == 0:
                m = self.send(x[:, 0])
                self.msg = m
                if c.get("tab"):
                    self.tab_logits = self.tab(m).view(2 * bs, N, N)   # own table from own message
                inc = self.recv(m.roll(bs, 0))[:, None]                # the other chunk's message
                x = x + inc if c.get("bc") else torch.cat([x[:, :1] + inc, x[:, 1:]], 1)
            elif c.get("scaf") and keep is not None:
                inc = self.recv2[r - 1](self.send2[r - 1](x[:, 0]).roll(bs, 0))
                inc = (inc * keep.repeat(2)[:, None])[:, None]
                x = torch.cat([x[:, :1] + inc, x[:, 1:]], 1)
        return self.out(self.norm(x[:bs, 0]))


@torch.no_grad()
def evaluate(model, seed, n):
    """One exchange only (scaffold rounds off)."""
    model.eval()
    gen = torch.Generator(device="cuda").manual_seed(10_000 + seed)
    acc = {}
    for k in range(1, KMAX + 1):
        fA, fB, v0, kk, y = sample(n, [k], gen)
        p = model(fA, fB, v0, kk).argmax(-1)
        acc[k] = float((p == y).float().mean())
        if k == 2:
            cnt = Fn.one_hot(fB, N).sum(1)
            mode = float((cnt.gather(1, p[:, None])[:, 0] == cnt.max(1).values).float().mean())
            v0b = torch.randint(0, N, (n,), generator=gen, device="cuda")
            ar = torch.arange(n, device="cuda")
            diff = fB[ar, fA[ar, v0]] != fB[ar, fA[ar, v0b]]           # the right answer changes
            sens = float((model(fA, fB, v0b, kk).argmax(-1) != p)[diff].float().mean())
    model.train()
    return acc, mode, sens


def one(arm, seed, steps, bs=512, lr=3e-4, every=1000):
    path = OUT / arm / f"seed{seed}_{steps}.json"
    if path.exists():
        return
    c = ARMS[arm]
    torch.manual_seed(seed)
    model = Net(c).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    kcur, cur, hist, t0, tab_on, off_at = 2, [], [], time.time(), bool(c.get("tab")), None
    for step in range(1, steps + 1):
        fA, fB, v0, k, y = sample(bs, list(range(1, kcur + 1)), gen)
        if c.get("mq"):  # fewer tables, mq queries each; recompute the answers
            fA, fB = (f[:bs // c["mq"]].repeat_interleave(c["mq"], 0) for f in (fA, fB))
            ar, v = torch.arange(bs, device="cuda"), v0
            for j in range(1, kcur + 1):
                v = torch.where(k >= j, (fA if j % 2 else fB)[ar, v], v)
            y = v
        keep = None
        if c.get("scaf"):
            a, b = c["scaf"]
            p = min(1.0, max(0.0, (b - step) / (b - a)))
            keep = (torch.rand(bs, device="cuda", generator=gen) < p).float() if p > 0 else None
        loss = Fn.cross_entropy(model(fA, fB, v0, k, keep), y)
        if tab_on:  # same scale as pointer2: one term per table
            t = torch.cat([fA, fB])
            loss = loss + 2 * Fn.cross_entropy(model.tab_logits.reshape(-1, N), t.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0:
            dev, mode, sens = evaluate(model, seed + 100, 500)
            hist.append(dict(step=step, dev=dev, mode=mode, sens=sens, kcur=kcur, tab=tab_on))
            if tab_on and c.get("drop") and dev[2] >= c["drop"]:
                tab_on, off_at = False, step
            if kcur < KMAX and dev[kcur] >= 0.9 and not (c.get("scaf") and step < c["scaf"][1]):
                kcur += 1
                cur.append(step)
            if kcur == KMAX and min(dev.values()) >= 0.99:
                break
    test, mode, sens = evaluate(model, seed, 4000)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(arm=arm, cfg=c, n=N, seed=seed, steps=step, test_acc=test,
                                    mode=mode, sens=sens, curriculum=cur, tab_off=off_at,
                                    history=hist, seconds=time.time() - t0)))
    print(f"n{N} {arm} s{seed} {step} steps {time.time() - t0:.0f}s | " +
          " ".join(f"k{k}:{100 * a:.1f}" for k, a in test.items()) +
          f" | mode {100 * mode:.1f} sens {100 * sens:.1f} | cur {cur} off {off_at}", flush=True)


def main():
    if sys.argv[1] == "one":
        torch.set_num_threads(2)
        return one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    steps, procs, seeds, arms = sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), sys.argv[5].split(",")

    def go(j):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "bidir.discover", "one", j[1], j[0], steps],
                           capture_output=True, text=True)
        print(r.stdout.strip() or f"FAILED {j}: {r.stderr[-600:]}", flush=True)

    with ThreadPoolExecutor(procs) as ex:
        list(ex.map(go, [(s, a) for s in seeds for a in arms]))


if __name__ == "__main__":
    main()
