"""E5 (review response, 2026-12-18): rerun the RoBERTa `4 passes, 128 once` model at blocks of 2,
whose seed 4 ended at the no-message error (FINDINGS §20), with channel diagnostics logged.

Training is pretrained.run() step for step (same seed, data order, optimiser, schedule, 15
epochs, patience 4); diagnostics run in eval mode under no_grad and draw no random numbers, so
they do not change the training trajectory (GPU kernels are not bit-deterministic, so the rerun
need not reproduce the failure exactly). Every DIAG_EVERY steps, on dev:
  uas, cross_acc        accuracy on all arcs / on arcs crossing a chunk boundary
  cross_acc_rolled      the same with every sentence given another sentence's messages
  use = cross_acc - cross_acc_rolled   how much the model relies on message content
  const_bits            fraction of the 128 bits whose sign is the same for >= 98% of chunks
  bit_entropy           mean per-bit binary entropy (bits; 1 = balanced)
  sat                   fraction of pre-sign values with |z| > 3 (tanh-STE gradient < 0.01)
  ste_grad              mean (1 - tanh(z)^2), the straight-through gradient factor
and, averaged over the training steps since the last diagnosis:
  loss, grad_msg        train loss and gradient norm of the sender projection (msg.proj)
plus weight norms of the receiver value map (mv) and the zero-initialised injection (inj[0]).

Outputs results/e5/<name>/seed<k>.{json,npz,pt}; the published runs are not touched.

    python -m bidir.e5_failed_seed --seeds 4 0
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .data import ROOT
from .pretrained import PLM, PtParser, batches, prepare, share_gpu
from .rounds import blk, masks

OUT = ROOT / "results" / "e5"
NAME, L = "pt_L2o0_d128q1_R4once", 2
DIAG_EVERY = 98  # about 4 times per epoch (392 steps)


def cfg():
    return blk(L, 128, 4, once=True, enc="pt")


class Probe:
    """Forward hooks on the sender: record pre-sign z, optionally roll messages across the batch."""

    def __init__(self, model):
        self.roll, self.rec, self.zs = False, False, []
        model.msg.proj.register_forward_hook(self._z)
        model.msg.register_forward_hook(self._m)

    def _z(self, mod, inp, out):
        if self.rec:
            self.zs.append(out.detach().float())

    def _m(self, mod, inp, out):
        return out.roll(1, 0) if self.roll else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[4, 0])
    ap.add_argument("--gpu-gb", type=float, default=10)
    ap.add_argument("--no-ckpt", action="store_true", help="skip the 390 MB state dict")
    a = ap.parse_args()
    for s in a.seeds:
        share_gpu(a.gpu_gb, lambda j: run(j, ckpt=not a.no_ckpt))(s)


def run(seed, ckpt=True, epochs=15, patience=4, bs=32, lr=2e-5, head_lr=1e-3, warmup=500):
    path = OUT / NAME / f"seed{seed}.json"
    if path.exists():
        print("cached", path)
        return
    c = cfg()
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    d = prepare("en_ewt")
    model = PtParser(c, PLM["en_ewt"]).cuda()
    probe = Probe(model)
    enc = set(model.emb.parameters()) | set(model.layers.parameters())
    opt = torch.optim.AdamW([{"params": list(enc), "lr": lr},
                             {"params": [p for p in model.parameters() if p not in enc],
                              "lr": head_lr}], weight_decay=0.01)
    total = epochs * ((len(d["train"]) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min((st + 1) / warmup, max(0.0, (total - st) / (total - warmup))))
    rng, best, t0 = random.Random(seed), (-1.0, None, -1), time.time()

    @torch.no_grad()
    def predict(split, roll=False, rec=False):
        model.eval()
        probe.roll, probe.rec, probe.zs = roll, rec, []
        out = {k: [] for k in ("sid", "dep", "n", "gold", "pred")}
        alive = []
        for b in batches(d[split], 128):
            with torch.autocast("cuda", torch.bfloat16):
                S = model(b)
            if rec:  # chunks that hold at least one word
                C = probe.zs[-1].size(1)
                alive.append((torch.arange(C, device=S.device)[None] * L < b["n"][:, None]))
            T = S.size(1)
            valid = b["Y"] != -100
            bi, ti = valid.nonzero(as_tuple=True)
            gold, pr = b["Y"][bi, ti], S.argmax(-1)[bi, ti]
            for k, v in (("sid", np.array(b["g"])[bi.cpu().numpy()]), ("dep", ti.cpu()),
                         ("n", b["n"][bi].cpu()), ("gold", torch.where(gold == T, -1, gold).cpu()),
                         ("pred", torch.where(pr == T, -1, pr).cpu())):
                out[k].append(np.asarray(v))
        probe.roll = probe.rec = False
        out = {k: np.concatenate(v) for k, v in out.items()}
        z = torch.cat([zz[al] for zz, al in zip(probe.zs, alive)]) if rec else None
        return out, float((out["gold"] == out["pred"]).mean()), z

    def cross_acc(out):
        cr, _ = masks("uas", out, L)
        return float((out["gold"] == out["pred"])[cr].mean())

    log, win_loss, win_g, step = [], [], [], 0

    def diagnose(ep):
        out, uas, z = predict("dev", rec=True)
        rolled, _, _ = predict("dev", roll=True)
        p = (z >= 0).float().mean(0)
        ent = -(p * p.clamp(min=1e-9).log2() + (1 - p) * (1 - p).clamp(min=1e-9).log2())
        t = torch.tanh(z)
        ca, cr = cross_acc(out), cross_acc(rolled)
        rec = dict(step=step, epoch=ep, uas=uas, cross_acc=ca, cross_acc_rolled=cr, use=ca - cr,
                   const_bits=float(((p >= 0.98) | (p <= 0.02)).float().mean()),
                   bit_entropy=float(ent.mean()), sat=float((z.abs() > 3).float().mean()),
                   ste_grad=float((1 - t ** 2).mean()),
                   loss=float(np.mean(win_loss)) if win_loss else None,
                   grad_msg=float(np.mean(win_g)) if win_g else None,
                   mv_norm=float(model.mv.weight.norm()), inj_norm=float(model.inj[0].weight.norm()))
        log.append(rec)
        win_loss.clear(), win_g.clear()
        print(f"seed {seed} ep {ep} step {step}: " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
            if k not in ("step", "epoch")), flush=True)
        model.train()

    diagnose(-1)
    for ep in range(epochs):
        model.train()
        for b in batches(d["train"], bs, rng):
            with torch.autocast("cuda", torch.bfloat16):
                S = model(b)
            loss = Fn.cross_entropy(S.flatten(0, 1), b["Y"].flatten())
            opt.zero_grad()
            loss.backward()
            win_g.append(float(model.msg.proj.weight.grad.norm()))
            win_loss.append(float(loss))
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            if step % DIAG_EVERY == 0:
                diagnose(ep)
        acc = predict("dev")[1]
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        if ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    out, test, _ = predict("test")
    rolled, _, _ = predict("test", roll=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **out)
    path.write_text(json.dumps(dict(
        name=NAME, cfg=c, seed=seed, lr=lr, test_acc=test, dev_acc=best[0], best_epoch=best[2],
        epochs_run=ep + 1, seconds=time.time() - t0,
        test_cross_err=100 * (1 - cross_acc(out)),
        test_cross_err_rolled=100 * (1 - cross_acc(rolled)), log=log), indent=1))
    if ckpt:
        torch.save(model.state_dict(), path.with_suffix(".pt"))
    print(f"seed {seed} done: test UAS {test:.4f}, crossing err {100 * (1 - cross_acc(out)):.2f}"
          f" (rolled {100 * (1 - cross_acc(rolled)):.2f})", flush=True)


if __name__ == "__main__":
    main()
