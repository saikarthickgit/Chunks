"""Long inputs: IMDB sentiment (reviews up to 1024 words) + encoder latency up to 4096 words.

Classifier: masked mean and max pooling of the token states, plus the note if the encoder has
one, then the paper's MLP head. Accuracy runs use cuDNN; speed runs use the fused kernel for
every LSTM design (all readers at once), so recurrent designs are timed at their best.

    python -m bidir.longdoc acc --jobs 3
    python -m bidir.longdoc eff
    python -m bidir.longdoc report
"""
import argparse
import json
import pickle
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .bench import MODELS, LstmWrap, TfEncoder
from .data import ROOT
from .encoders import Head
from .mingru import MinGRUEncoder

OUT = ROOT / "results" / "longdoc"
MAXLEN = 1024
LONG_MODELS = ["bilstm", "bilstm_small", "fwd", "fwd_last", "fwd_k2", "fwd_k4", "fwd_k8",
               "meet_k2", "meet_k4", "meet_k8", "tf2_pre", "mingru1", "mingru2",
               "meet_k2_win2", "fwd_last_win2", "bichunk_k2", "bichunk_k4"]
# the post-norm Transformer stays at chance on IMDB at lr 1e-3 (checked); pre-norm learns
SCALE_N = [256, 1024, 4096]


def tokenize(text):
    return re.findall(r"[a-z0-9']+|[^\sa-z0-9']", text.lower().replace("<br />", " "))


def prepare():
    path = ROOT / "data" / "cache" / "imdb.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    import pyarrow.parquet as pq
    raw = {s: pq.read_table(ROOT / "data" / "imdb" / f"{s}.parquet").to_pandas()
           for s in ("train", "test")}
    docs = {s: [(tokenize(t)[:MAXLEN], int(y)) for t, y in zip(d.text, d.label)]
            for s, d in raw.items()}
    rng = random.Random(0)
    rng.shuffle(docs["train"])
    docs["dev"], docs["train"] = docs["train"][:2500], docs["train"][2500:]
    wc = Counter(w for toks, _ in docs["train"] for w in toks)
    vocab = {w: i + 2 for i, w in enumerate(sorted(w for w, c in wc.items() if c >= 3))}
    d = {"n_words": len(vocab) + 2, "n_upos": 1}
    for s in ("train", "dev", "test"):
        d[s] = [([vocab.get(w, 1) for w in toks], y) for toks, y in docs[s]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(d))
    return d


def build_encoder(key, d):
    _, kind, arg = MODELS[key]
    if kind in ("lstm", "lstm_fused"):
        enc = LstmWrap(arg, d["n_words"], 1, 0)
        enc.e.fused = kind == "lstm_fused"
        return enc
    if kind == "tf":
        return TfEncoder(d["n_words"], 1, 0, norm_first=arg == "pre")
    if kind == "mingru":
        return MinGRUEncoder(d["n_words"], 1, 0, layers=arg)
    raise ValueError(key)


class DocModel(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.head = Head(2 * enc.dim + enc.note_dim, 2)

    def forward(self, b):
        H, note = self.enc(b)
        mask = (torch.arange(H.size(1), device=H.device)[None] < b["n"][:, None]).unsqueeze(-1)
        mean = (H * mask).sum(1) / b["n"][:, None]
        mx = H.masked_fill(~mask, float("-inf")).amax(1)
        r = torch.cat([mean, mx] + ([note] if note is not None else []), -1)
        return self.head(r)


def batches(docs, bs, shuffle, rng):
    order = sorted(range(len(docs)), key=lambda i: len(docs[i][0]))
    groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(groups)
    return groups


def tensorize(docs, ids, dev):
    T = max(len(docs[i][0]) for i in ids)
    W = torch.zeros(len(ids), T, dtype=torch.long)
    for k, i in enumerate(ids):
        W[k, :len(docs[i][0])] = torch.tensor(docs[i][0])
    n = torch.tensor([max(len(docs[i][0]), 1) for i in ids])
    y = torch.tensor([docs[i][1] for i in ids])
    return {"W": W.to(dev), "P": torch.zeros_like(W).to(dev), "n": n.to(dev)}, y.to(dev)


@torch.no_grad()
def evaluate(model, docs, dev, bs=64):
    model.eval()
    ok = 0
    for g in batches(docs, bs, False, None):
        b, y = tensorize(docs, g, dev)
        ok += (model(b).argmax(-1) == y).sum().item()
    return ok / len(docs)


def run_acc(key, seed, epochs=5, bs=32):
    path = OUT / "acc" / key / f"seed{seed}.json"
    if path.exists():
        return str(path), "cached"
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    d = prepare()
    model = DocModel(build_encoder(key, d)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng, best, t_train = random.Random(seed), (-1.0, None, -1), 0.0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for g in batches(d["train"], bs, True, rng):
            b, y = tensorize(d["train"], g, "cuda")
            loss = Fn.cross_entropy(model(b), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        torch.cuda.synchronize()
        t_train += time.time() - t0
        acc = evaluate(model, d["dev"], "cuda")
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    test = evaluate(model, d["test"], "cuda")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(model=key, seed=seed, test_acc=test, dev_acc=best[0],
                                    best_epoch=best[2], train_seconds=t_train, epochs=epochs,
                                    params=sum(p.numel() for p in model.parameters()))))
    return str(path), f"test {test:.4f}"


def speed_key(key):
    """LSTM designs are timed with the fused kernel (readers in parallel)."""
    return f"{key}_fused" if f"{key}_fused" in MODELS else key


@torch.no_grad()
def run_eff():
    torch.set_num_threads(4)
    d = prepare()
    path = OUT / "eff.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for key in LONG_MODELS + ["bilstm_cudnn"]:
        if key in res:
            continue
        torch.manual_seed(0)
        enc = build_encoder("bilstm" if key == "bilstm_cudnn" else speed_key(key), d)
        model = DocModel(enc).cuda().eval()
        # throughput over the test set (batch 32), after a full untimed pass
        groups = batches(d["test"], 32, False, None)
        bt = [tensorize(d["test"], g, "cuda")[0] for g in groups]
        for b in bt:
            model(b)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for b in bt:
            model(b)
        torch.cuda.synchronize()
        row = dict(docs_per_s=len(d["test"]) / (time.perf_counter() - t0),
                   peak_mb=(torch.cuda.max_memory_allocated() - base) / 2**20,
                   params=sum(p.numel() for p in model.parameters()), latency_ms={})
        del bt
        # single-document latency, encoder + classifier, batch 1
        for n in SCALE_N:
            b = {"W": torch.randint(2, d["n_words"], (1, n), device="cuda"),
                 "P": torch.zeros(1, n, dtype=torch.long, device="cuda"),
                 "n": torch.tensor([n], device="cuda")}
            ts = []
            for k in range(13):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(b)
                torch.cuda.synchronize()
                if k >= 3:
                    ts.append(time.perf_counter() - t0)
            row["latency_ms"][str(n)] = 1e3 * min(ts)
        res[key] = row
        print(key, row, flush=True)
        path.write_text(json.dumps(res, indent=1))
        del model
        torch.cuda.empty_cache()


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    acc = {}
    for f in (OUT / "acc").glob("*/seed*.json"):
        r = json.loads(f.read_text())
        acc.setdefault(r["model"], []).append(r)
    E = json.loads((OUT / "eff.json").read_text()) if (OUT / "eff.json").exists() else {}
    L = ["# Long inputs: IMDB sentiment + latency up to 4,096 words",
         "_Generated by `python -m bidir.longdoc report`._\n",
         "IMDB, reviews truncated to 1,024 words (median 174 words); 22,500 train / 2,500 dev / "
         "25,000 test. Accuracy % = mean (s.d.) over seeds at the best dev epoch (5 epochs). "
         "Speed on the RTX 4090 in fp32 with TF32 matmuls; LSTM designs use the fused kernel "
         "(readers in parallel) except the row marked cuDNN. Latency = one document, encoder + "
         "classifier, fastest of 10.\n",
         "| encoder | IMDB acc | seeds | params (M) | GPU docs/s (batch 32) | peak MB | "
         "latency 256 w (ms) | 1,024 w | 4,096 w |", "|---" * 9 + "|"]
    for key in LONG_MODELS + ["bilstm_cudnn"]:
        rs = acc.get("bilstm" if key == "bilstm_cudnn" else key, [])
        a = (f"{100*np.mean([r['test_acc'] for r in rs]):.2f} "
             f"({100*np.std([r['test_acc'] for r in rs]):.2f})") if rs else "–"
        e = E.get(key)
        lab = MODELS["bilstm"][0] + ", cuDNN" if key == "bilstm_cudnn" else MODELS[key][0]
        if MODELS.get(key, ("", ""))[1] == "lstm" and speed_key(key) == key:
            lab += ", cuDNN (no fused kernel: hidden 90 is not a power of 2)"
        if e is None:
            L.append(f"| {lab} | {a} | {len(rs)} | " + " | ".join(["–"] * 6) + " |")
            continue
        lat = e["latency_ms"]
        L.append(f"| {lab} | {a} | {len(rs)} | {e['params']/1e6:.2f} | {e['docs_per_s']:.0f} | "
                 f"{e['peak_mb']:.0f} | {lat['256']:.2f} | {lat['1024']:.2f} | "
                 f"{lat['4096']:.2f} |")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key in LONG_MODELS:
        rs, e = acc.get(key), E.get(key)
        if not rs or not e:
            continue
        x, y = e["latency_ms"]["1024"], 100 * np.mean([r["test_acc"] for r in rs])
        col = "C3" if key.startswith("meet") else ("C1" if key.startswith("fwd_") else "C7")
        ax.scatter(x, y, c=col)
        ax.annotate(MODELS[key][0], (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("latency for one 1,024-word document (ms, log)")
    ax.set_ylabel("IMDB accuracy %")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "long_tradeoff.png", dpi=150)
    L.append("\n![accuracy vs latency](long_tradeoff.png)")
    (ROOT / "REPORT_long.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["acc", "eff", "report"])
    ap.add_argument("--models", nargs="*", default=LONG_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    if a.stage == "eff":
        return run_eff()
    prepare()
    jobs = [(m, s) for m in a.models for s in a.seeds]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(run_acc, *j): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)}] {futs[f]} -> {f.result()[1]}", flush=True)


if __name__ == "__main__":
    main()
