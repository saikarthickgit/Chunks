"""E11d: follow-ups to `grow` (discover2.py), n = 16, 128 bits, no table loss.

grow80  as `grow`, but the asked table grows at >= 80% dev accuracy instead of 90%.
fix8    control: only the first 8 entries are ever asked for, from step 0, and the table never grows.
fix4    the same with 4.   Also records, at the current m, how often the answer is a most common asked value (mode_m).

    python -m bidir.discover3 one <arm> <seed> <steps>      python -m bidir.discover3 sweep <steps> <procs> <seeds> <arms>
"""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .discover import ARMS, KMAX, N, OUT, Net, evaluate, sample

ARMS2 = {"grow80": dict(ARMS["base"], grow=4, gate=0.8), "fix8": dict(ARMS["base"], grow=8, gate=9.0),
         "fix4": dict(ARMS["base"], grow=4, gate=9.0)}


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
    p = model(fA, fB, v0, k).argmax(-1)
    c = Fn.one_hot(fB[:, :m], N).sum(1)
    top = c.gather(1, p[:, None])[:, 0] == c.max(1).values
    return float((p == y).float().mean()), float(top.float().mean())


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
            am, mm = acc_m(model, seed, m)
            dev, mode, sens = evaluate(model, seed + 100, 500)
            hist.append(dict(step=step, m=m, acc_m=am, mode_m=mm, dev=dev, mode=mode, sens=sens, kcur=kcur, tab=tab))
            if tab and dev[2] >= c["drop"]:
                tab, off = False, step
            if m < N and am >= c["gate"]:
                m += 1
                grew.append(step)
            elif m == N and arm == "grow80" and kcur < KMAX and dev[kcur] >= 0.9:
                kcur += 1
                cur.append(step)
            if kcur == KMAX and min(dev.values()) >= 0.99:
                break
    test, mode, sens = evaluate(model, seed, 4000)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(arm=arm, cfg=c, n=N, seed=seed, steps=step, test_acc=test, mode=mode, sens=sens,
                                    m=m, acc_m=am, mode_m=mm, grew=grew, curriculum=cur, tab_off=off, history=hist,
                                    seconds=time.time() - t0)))
    print(f"n{N} {arm} s{seed} {step} steps {time.time() - t0:.0f}s | " +
          " ".join(f"k{k}:{100 * a:.1f}" for k, a in test.items()) +
          f" | mode {100 * mode:.1f} sens {100 * sens:.1f} | m {m} acc_m {100 * am:.1f} mode_m {100 * mm:.1f} grew {grew} cur {cur} off {off}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        torch.set_num_threads(2)
        one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        def go(j):
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "bidir.discover3", "one", j[1], j[0], sys.argv[2]],
                               capture_output=True, text=True)
            print(r.stdout.strip() or f"FAILED {j}: {r.stderr[-600:]}", flush=True)
        with ThreadPoolExecutor(int(sys.argv[3])) as ex:
            list(ex.map(go, [(s, a) for a in sys.argv[5].split(",") for s in sys.argv[4].split(",")]))
