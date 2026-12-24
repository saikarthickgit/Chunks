"""Compute and latency accounting for the rounds study (reviewer: "matched bits is not matched
compute or latency"). Measures, per configuration, on one GPU:

  params, forward FLOPs per batch (torch FlopCounterMode; LSTM FLOPs counted analytically,
  since cuDNN RNN kernels are not seen by the counter), training-step time (forward + backward +
  AdamW, ms), inference latency (forward, ms), and the number of exchanges = synchronisation
  barriers a distributed deployment would need.

Untrained weights: cost does not depend on the weights. Same fixed batches for every config.

    python -m bidir.cost            # -> results/cost/cost.json, REPORT_cost.md
"""
import json
import time

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from . import pointer2 as P2
from .channel import Parser, batches, load, step
from .data import ROOT
from .rounds import BUDGET, blk, full

OUT = ROOT / "results" / "cost"
WARM, REPS = 10, 50


def lstm_flops(model, b):
    """2 * MACs of every nn.LSTM call, counted from the shapes seen on one forward."""
    tot = [0]

    def hook(mod, inp, out):
        x = inp[0]
        seq = x.data.size(0) if hasattr(x, "batch_sizes") else x.numel() // x.size(-1)
        H, I = mod.hidden_size, mod.input_size
        dirs = 2 if mod.bidirectional else 1
        per_tok = 0
        for layer in range(mod.num_layers):
            inn = I if layer == 0 else H * dirs
            per_tok += dirs * 4 * H * (inn + H) * 2
        tot[0] += seq * per_tok

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.LSTM)]
    with torch.no_grad():
        model(b["W"], b["P"], b["n"])
    for h in hs:
        h.remove()
    return tot[0]


def timed(fn):
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    out = []
    for _ in range(REPS):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    out.sort()
    return out[len(out) // 2]  # median ms


def parser_cost(name, c, d, bs=32):
    torch.manual_seed(0)
    model = Parser(d["n_words"], d["n_upos"], c, "uas").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b = next(b for b in batches(d, "dev", "uas", bs) if b["W"].size(1) >= 20)  # one fixed batch
    model.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(b["W"], b["P"], b["n"])
    flops = fc.get_total_flops() + lstm_flops(model, b)

    def infer():
        with torch.no_grad():
            model(b["W"], b["P"], b["n"])

    def train():
        loss = step(model, b)[0]
        opt.zero_grad()
        loss.backward()
        opt.step()

    lat = timed(infer)
    model.train()
    tr = timed(train)
    R = c.get("R", 1)
    ex = 0 if c.get("kind") == "full" or not c.get("d") else (1 if c.get("once") else R)
    return dict(name=name, params=sum(p.numel() for p in model.parameters()), gflops=flops / 1e9,
                infer_ms=lat, train_ms=tr, exchanges=ex, batch=bs, T=int(b["W"].size(1)))


def pointer_cost(c, bs=512):
    torch.manual_seed(0)
    model = P2.Pointer2(c).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    gen = torch.Generator(device="cuda").manual_seed(0)
    fA, fB, v0, k, y = P2.sample(bs, list(range(1, P2.KMAX + 1)), gen)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(fA, fB, v0, k)

    def infer():
        with torch.no_grad():
            model(fA, fB, v0, k)

    def train():
        loss = nn.functional.cross_entropy(model(fA, fB, v0, k), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    lat = timed(infer)
    model.train()
    tr = timed(train)
    ex = 0 if c["kind"] == "full" or not c.get("b") else (1 if c.get("once") else c["R"])
    return dict(name=P2.name(c), params=sum(p.numel() for p in model.parameters()),
                gflops=fc.get_total_flops() / 1e9, infer_ms=lat, train_ms=tr, exchanges=ex,
                batch=bs)


def parser_plan():
    C = {}
    for enc in (None, "tf"):
        pre = "tf_" if enc else ""
        C[pre + "full"] = full(enc)
        for L in (2, 4):
            C[f"{pre}L{L} 1x0"] = blk(L, 0, enc=enc)
            C[f"{pre}L{L} 1x128"] = blk(L, BUDGET, enc=enc)
            for R in (2, 4, 8):
                C[f"{pre}L{L} {R}x{BUDGET // R}"] = blk(L, BUDGET // R, R, enc=enc)
                C[f"{pre}L{L} {R} passes, 128 once"] = blk(L, BUDGET, R, once=True, enc=enc)
                if not enc:
                    C[f"{pre}L{L} {R}x0"] = blk(L, 0, R)
    return C


def pointer_plan():
    C = [dict(kind="full", depth=dd) for dd in (3, 8)]
    for R in (2, 4, 8):
        C.append(dict(kind="chunk", R=R, b=8))
    C += [dict(kind="chunk", R=8, b=b, once=True) for b in (2, 8, 32)]
    C.append(dict(kind="chunk", R=8, b=0))
    return C


def table(rows, ref_of):
    out = ["| config | params | GFLOPs fwd | rel. FLOPs | infer ms | train-step ms | rel. train | "
           "exchanges |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ref = ref_of(r)
        out.append(f"| {r['name']} | {r['params']:,} | {r['gflops']:.3f} | "
                   f"{r['gflops'] / ref['gflops']:.2f} | {r['infer_ms']:.2f} | "
                   f"{r['train_ms']:.2f} | {r['train_ms'] / ref['train_ms']:.2f} | "
                   f"{r['exchanges']} |")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    d = load("uas")
    prs = [parser_cost(n, c, d) for n, c in parser_plan().items()]
    os_ = [pointer_cost(c) for c in pointer_plan()]
    (OUT / "cost.json").write_text(json.dumps(dict(parser=prs, pointer=os_), indent=1))
    byname = {r["name"]: r for r in prs}

    def pref(r):  # reference: the once control with the same passes (or 1x128 for R = 1)
        nm = r["name"]
        if " " not in nm:
            return r
        pre, rest = nm.split(" ", 1)
        R = rest.split("x")[0].split(" ")[0]
        return byname.get(f"{pre} {R} passes, 128 once", byname[f"{pre} 1x128"])

    pref_ = {r["name"]: r for r in os_}
    lines = ["# Compute and latency per configuration (bidir/cost.py)", "",
             f"{time.strftime('%Y-%m-%d %H:%M')}; {torch.cuda.get_device_name(0)}; untrained "
             f"weights; median of {REPS} timed calls after {WARM} warm-up calls; one GPU, both "
             "chunks on it, so no network time. *rel.* = relative to the once control with the "
             "same passes (parsing) or to R8_b8_once (pointer). *exchanges* = synchronisation "
             "barriers a deployment across devices would need.", "",
             "## Parsing (EWT dev batch of 32 sentences, head selection)", ""]
    lines += table(prs, pref)
    lines += ["", "## Pointer chasing (n = 16, batch 512)", ""]
    lines += table(os_, lambda r: pref_["R8_b8_once"])
    (ROOT / "REPORT_cost.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
