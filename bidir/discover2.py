"""E11c: two follow-ups to discover.py at n = 16, one exchange, k = 1-2 only until the full table is in use.

grow    no table loss. Only the first m table entries are ever asked for (v0 and every asked value < m; the
        other entries are random and never asked). m starts at 4 and grows by one each time dev accuracy at k = 2,
        measured at the current m, is >= 90%. Model, budget (128 bits), batch, optimiser as `base`. Tests at m = n.
drop256 table loss at 256 bits, switched off for good once dev k = 2 >= 90%; then trained on with the task loss only.

    python -m bidir.discover2 one <arm> <seed> <steps>      python -m bidir.discover2 sweep <steps> <procs> <seeds> <arms>
"""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .discover import ARMS, KMAX, N, OUT, Net, evaluate, sample

ARMS2 = {"grow": dict(ARMS["base"], grow=4), "drop256": dict(R=8, bits=256, tab=True, drop=0.9)}


def sample_m(bs, ks, gen, m):
    if m >= N:
        return sample(bs, ks, gen)
    r = lambda hi, *s: torch.randint(0, hi, s, generator=gen, device="cuda")
    fA, fB = (torch.cat([r(m, bs, m), r(N, bs, N - m)], 1) for _ in range(2))
    v0, k = r(m, bs), torch.tensor(ks, device="cuda")[r(len(ks), bs)]
    v, ar = v0, torch.arange(bs, device="cuda")
    for j in range(1, max(ks) + 1):
        v = torch.where(k >= j, (fA if j % 2 else fB)[ar, v], v)
    return fA, fB, v0, k, v


@torch.no_grad()
def acc_m(model, seed, m, n=2000):
    gen = torch.Generator(device="cuda").manual_seed(20_000 + seed)
    fA, fB, v0, k, y = sample_m(n, [2], gen, m)
    return float((model(fA, fB, v0, k).argmax(-1) == y).float().mean())


def one(arm, seed, steps, bs=512, lr=3e-4, every=500):
    path = OUT / arm / f"seed{seed}_{steps}.json"
    if path.exists():
        return
    c = ARMS2[arm]
    torch.manual_seed(seed)
    model = Net(c).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    gen = torch.Generator(device="cuda").manual_seed(seed)
    m, kcur, tab, off, grew, cur, hist, t0 = c.get("grow", N), 2, bool(c.get("tab")), None, [], [], [], time.time()
    for step in range(1, steps + 1):
        fA, fB, v0, k, y = sample_m(bs, list(range(1, kcur + 1)), gen, m)
        loss = Fn.cross_entropy(model(fA, fB, v0, k), y)
        if tab:
            loss = loss + 2 * Fn.cross_entropy(model.tab_logits.reshape(-1, N), torch.cat([fA, fB]).reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0:
            am = acc_m(model, seed, m)
            dev, mode, sens = evaluate(model, seed + 100, 500)
            hist.append(dict(step=step, m=m, acc_m=am, dev=dev, mode=mode, sens=sens, kcur=kcur, tab=tab))
            if tab and dev[2] >= c["drop"]:
                tab, off = False, step
            if m < N and am >= 0.9:
                m += 1
                grew.append(step)
            elif m == N and arm == "grow" and kcur < KMAX and dev[kcur] >= 0.9:
                kcur += 1
                cur.append(step)
            if kcur == KMAX and min(dev.values()) >= 0.99:
                break
    test, mode, sens = evaluate(model, seed, 4000)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(arm=arm, cfg=c, n=N, seed=seed, steps=step, test_acc=test, mode=mode, sens=sens,
                                    m=m, grew=grew, curriculum=cur, tab_off=off, history=hist,
                                    seconds=time.time() - t0)))
    print(f"n{N} {arm} s{seed} {step} steps {time.time() - t0:.0f}s | " +
          " ".join(f"k{k}:{100 * a:.1f}" for k, a in test.items()) +
          f" | mode {100 * mode:.1f} sens {100 * sens:.1f} | m {m} grew {grew} cur {cur} off {off}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        torch.set_num_threads(2)
        one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        def go(j):
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "bidir.discover2", "one", j[1], j[0], sys.argv[2]],
                               capture_output=True, text=True)
            print(r.stdout.strip() or f"FAILED {j}: {r.stderr[-600:]}", flush=True)
        with ThreadPoolExecutor(int(sys.argv[3])) as ex:
            list(ex.map(go, [(s, a) for a in sys.argv[5].split(",") for s in sys.argv[4].split(",")]))
