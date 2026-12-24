"""Part B: speed and memory of the designs (tests 8, 9 and the GPU run).

Times the encoder and the all-pairs scorer (every ordered pair i != j through cmp + MLP head)
separately, batch size 1, untrained weights (cost does not depend on the values).

    python -m bidir.speed            # CPU + GPU timing, CPU + GPU memory
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

from .data import ROOT
from .encoders import DESIGNS, Encoder, PairModel

OUT = ROOT / "results" / "speed"
SPEED_DESIGNS = ["full", "full_small", "fwd", "split_none_p0.5", "split_seam_p0.5",
                 "split_overlap_p0.5", "fwd2_seam_p0.5"]
LENGTHS = [16, 32, 64, 128, 256, 512, 1024, 2048]
ROWS = 64  # rows of the n x n pair grid scored per chunk


def build(design, dev):
    torch.manual_seed(0)
    return PairModel(Encoder(20000, 18, **DESIGNS[design])).to(dev).eval()


@torch.no_grad()
def score_all_pairs(model, H, note):
    n, out = H.size(1), []
    b = torch.zeros(1, dtype=torch.long, device=H.device)
    for r0 in range(0, n, ROWS):
        i = torch.arange(r0, min(r0 + ROWS, n), device=H.device).repeat_interleave(n)
        j = torch.arange(n, device=H.device).repeat(min(ROWS, n - r0))
        out.append(model.pair_logits(H, note, b.expand_as(i), i, j).view(-1, n))
    return torch.cat(out)


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_one(model, n, dev, reps):
    W = torch.randint(2, 20000, (1, n), device=dev)
    P = torch.randint(1, 18, (1, n), device=dev)
    L = torch.tensor([n], device=dev)
    enc_t, pair_t = [], []
    for k in range(reps + 1):  # first rep is warm-up
        sync(dev)
        t0 = time.perf_counter()
        H, note = model.enc(W, P, L)
        sync(dev)
        t1 = time.perf_counter()
        score_all_pairs(model, H, note)
        sync(dev)
        t2 = time.perf_counter()
        if k:
            enc_t.append(t1 - t0), pair_t.append(t2 - t1)
    return min(enc_t), min(pair_t)  # min: least disturbed by other load on the CPU


def timing(dev, reps):
    rows = []
    for design in SPEED_DESIGNS:
        model = build(design, dev)
        for n in LENGTHS:
            e, p = time_one(model, n, dev, reps)
            rows.append(dict(device=dev, design=design, n=n, encoder_s=e, pairs_s=p,
                             pair_share=p / (e + p)))
            print(dev, design, n, f"enc {e*1e3:.1f} ms  pairs {p*1e3:.1f} ms", flush=True)
    return rows


def _peak_rss_kb():
    # VmHWM resets on exec; ru_maxrss would inherit the parent's high-water mark
    with open("/proc/self/status") as f:
        return int(next(l for l in f if l.startswith("VmHWM")).split()[1])


def _rss_child(design, n, encoder_only):
    """Run in a fresh process: peak RSS growth (MB) of one forward pass on CPU."""
    torch.set_num_threads(1)
    model = build(design, "cpu")
    W = torch.randint(2, 20000, (1, n))
    base = _peak_rss_kb()  # before any forward pass
    with torch.no_grad():
        H, note = model.enc(W, torch.ones_like(W), torch.tensor([n]))
        if not encoder_only:
            score_all_pairs(model, H, note)
    print((_peak_rss_kb() - base) / 1024)


def memory(n):
    rows = []
    for design in SPEED_DESIGNS:
        for enc_only in (True, False):
            mb = float(subprocess.run(
                [sys.executable, "-m", "bidir.speed", "--rss-child", design, str(n),
                 str(int(enc_only))], capture_output=True, text=True, check=True,
                cwd=ROOT).stdout.split()[-1])
            row = dict(design=design, n=n, part="encoder" if enc_only else "encoder+pairs",
                       cpu_peak_rss_growth_mb=mb)
            if torch.cuda.is_available():
                model = build(design, "cuda")
                W = torch.randint(2, 20000, (1, n), device="cuda")
                with torch.no_grad():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = torch.cuda.memory_allocated()
                    H, note = model.enc(W, torch.ones_like(W), torch.tensor([n], device="cuda"))
                    if not enc_only:
                        score_all_pairs(model, H, note)
                    torch.cuda.synchronize()
                row["gpu_peak_mb"] = (torch.cuda.max_memory_allocated() - start) / 2**20
                del model, H, note
                torch.cuda.empty_cache()
            rows.append(row)
            print(row, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss-child", nargs=3)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--mem-n", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.rss_child:
        d, n, e = a.rss_child
        return _rss_child(d, int(n), bool(int(e)))
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)  # multi-threaded CPU timings were dominated by scheduling
    meta = dict(cpu_threads=torch.get_num_threads(), cpu=os.cpu_count(), rows_per_chunk=ROWS,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    res = dict(meta=meta, timing=timing("cpu", a.reps), memory=memory(a.mem_n))
    if torch.cuda.is_available():
        res["timing"] += timing("cuda", a.reps)
    (OUT / "speed.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
