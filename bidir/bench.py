"""Efficiency benchmark: accuracy, speed, memory and size of every encoder on three tasks.

Tasks (UD English EWT):
  edge_random  edge existence, random negatives        (pair head; UPOS given as input)
  edge_hard    edge existence, hard negatives           (pair head; UPOS given as input)
  upos         part-of-speech tagging                   (token head; no UPOS input)

Encoders: the LSTM designs from encoders.py, a 2-layer Transformer trained from scratch, and
pretrained DistilBERT / BERT-base / ModernBERT-base, frozen or fine-tuned (first sub-word per
word; for edge tasks a 32-dim UPOS embedding is concatenated after the encoder).

    python -m bidir.bench acc --jobs 3      # accuracy runs (parallel)
    python -m bidir.bench eff               # speed + memory (sequential, GPU otherwise idle)
    python -m bidir.bench report            # REPORT_bench.md
"""
import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .data import ROOT, load_treebank
from .edge import prepare
from .encoders import DESIGNS, Encoder, Head, cmp
from .mingru import MinGRUEncoder

OUT = ROOT / "results" / "bench"
TB = "en_ewt"
TASKS = ["edge_random", "edge_hard", "upos"]
HF = {"distilbert": "distilbert-base-uncased", "bert": "bert-base-uncased",
      "modernbert": "answerdotai/ModernBERT-base"}

MODELS = {  # key -> (label, kind, arg)
    "bilstm": ("BiLSTM, full (128+128)", "lstm", "full"),
    "bilstm_small": ("BiLSTM, small (90+90)", "lstm", "full_small"),
    "fwd": ("forward LSTM only", "lstm", "fwd"),
    "bwd": ("backward LSTM only", "lstm", "bwd"),
    "split": ("split, no note", "lstm", "split_none_p0.5"),
    "split_seam": ("split + seam (yours)", "lstm", "split_seam_p0.5"),
    "split_seam_shared": ("split + seam, shared weights, one call", "lstm",
                          "split_shared_seam_p0.5"),
    "split_overlap": ("split + overlap", "lstm", "split_overlap_p0.5"),
    "fwd2_seam": ("2 forward chunks + seam", "lstm", "fwd2_seam_p0.5"),
    "tf2": ("Transformer, 2 layers (scratch)", "tf", None),
    "tf2_pre": ("Transformer, 2 layers, pre-norm (scratch)", "tf", "pre"),
    "fwd_last": ("forward LSTM + last state (K=1)", "lstm", "chunks_fwd_k1"),
    **{f"fwd_k{K}": (f"{K} forward chunks + {K} notes", "lstm", f"chunks_fwd_k{K}")
       for K in (2, 4, 8)},
    **{f"meet_k{K}": (f"{K} meeting chunks + {K} notes", "lstm", f"chunks_meet_k{K}")
       for K in (2, 4, 8)},
    "split_seam_win2": ("split + seam + ±2-word window", "lstm", "split_seam_p0.5_win2"),
    "fwd_last_win2": ("forward LSTM + last state + ±2-word window", "lstm", "chunks_fwd_k1_win2"),
    "meet_k2_win2": ("2 meeting chunks + notes + ±2-word window", "lstm", "chunks_meet_k2_win2"),
    "bichunk_k2": ("BiLSTM inside each of 2 chunks + notes", "lstm", "chunks_bi_k2"),
    "bichunk_k4": ("BiLSTM inside each of 4 chunks + notes", "lstm", "chunks_bi_k4"),
    "mingru1": ("minGRU, bidirectional, 1 layer (parallel scan)", "mingru", 1),
    "mingru2": ("minGRU, bidirectional, 2 layers (parallel scan)", "mingru", 2),
    # same trained models, GPU inference with all readers at once (bidir/triton_lstm.py)
    "bilstm_fused": ("BiLSTM, full — fused kernel", "lstm_fused", "full"),
    "fwd_fused": ("forward LSTM only — fused kernel", "lstm_fused", "fwd"),
    "split_seam_fused": ("split + seam (yours) — fused, halves in parallel", "lstm_fused",
                         "split_seam_p0.5"),
    "fwd2_seam_fused": ("2 forward chunks + seam — fused, chunks in parallel", "lstm_fused",
                        "fwd2_seam_p0.5"),
}
for _k in ["fwd_last", "fwd_k2", "fwd_k4", "fwd_k8", "meet_k2", "meet_k4", "meet_k8",
           "split_seam_win2", "fwd_last_win2", "meet_k2_win2", "bichunk_k2", "bichunk_k4"]:
    MODELS[f"{_k}_fused"] = (MODELS[_k][0] + " — fused, readers in parallel", "lstm_fused",
                             MODELS[_k][2])
for _k, _name in HF.items():
    _lab = {"distilbert": "DistilBERT", "bert": "BERT-base", "modernbert": "ModernBERT-base"}[_k]
    MODELS[f"{_k}_frozen"] = (f"{_lab}, frozen", "hf", (_name, True))
    MODELS[f"{_k}_ft"] = (f"{_lab}, fine-tuned", "hf", (_name, False))


# ---------------------------------------------------------------- encoders
class LstmWrap(nn.Module):
    def __init__(self, design, n_words, n_upos, pdim):
        super().__init__()
        self.e = Encoder(n_words, n_upos, pdim=pdim, **DESIGNS[design])
        self.dim, self.note_dim = self.e.dim, self.e.note_dim

    def forward(self, b):
        return self.e(b["W"], b["P"], b["n"])


class TfEncoder(nn.Module):
    """Word (+UPOS) embeddings -> 256, sinusoidal positions, 2 layers (post-norm unless
    norm_first), 4 heads."""

    def __init__(self, n_words, n_upos, pdim, d=256, layers=2, heads=4, ff=512, max_len=4096,
                 norm_first=False):
        super().__init__()
        self.wemb = nn.Embedding(n_words, 100, padding_idx=0)
        self.pemb = nn.Embedding(n_upos, pdim, padding_idx=0) if pdim else None
        self.proj = nn.Linear(100 + pdim, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        self.tf = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, ff, 0.1, batch_first=True,
                                       norm_first=norm_first), layers,
            enable_nested_tensor=False)
        self.dim, self.note_dim = d, 0

    def forward(self, b):
        x = self.wemb(b["W"])
        if self.pemb is not None:
            x = torch.cat([x, self.pemb(b["P"])], -1)
        x = self.proj(x) + self.pe[:x.size(1)]
        pad = torch.arange(x.size(1), device=x.device)[None] >= b["n"][:, None]
        return self.tf(x, src_key_padding_mask=pad), None


class HFWrap(nn.Module):
    def __init__(self, name, freeze, n_upos, pdim):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(name)
        self.freeze = freeze
        if freeze:
            self.m.requires_grad_(False)
        self.pemb = nn.Embedding(n_upos, pdim, padding_idx=0) if pdim else None
        self.dim, self.note_dim = self.m.config.hidden_size + pdim, 0

    def forward(self, b):
        if self.freeze:
            self.m.eval()
            with torch.no_grad():
                out = self.m(input_ids=b["S"], attention_mask=b["M"]).last_hidden_state
        else:
            out = self.m(input_ids=b["S"], attention_mask=b["M"]).last_hidden_state
        H = out.gather(1, b["F"].unsqueeze(-1).expand(-1, -1, out.size(-1)))
        if self.pemb is not None:
            H = torch.cat([H, self.pemb(b["P"])], -1)
        return H, None


class Model(nn.Module):
    def __init__(self, enc, task, n_tags):
        super().__init__()
        self.enc, self.task = enc, task
        d = enc.dim + enc.note_dim
        self.head = Head(4 * enc.dim + enc.note_dim, 1) if task != "upos" else Head(d, n_tags)

    def forward(self, b):
        H, note = self.enc(b)
        if self.task == "upos":
            if note is not None:
                H = torch.cat([H, note.unsqueeze(1).expand(-1, H.size(1), -1)], -1)
            return self.head(H)  # (B, T, tags)
        r = cmp(H[b["b"], b["i"]], H[b["b"], b["j"]])
        if note is not None:
            r = torch.cat([r, note[b["b"]]], -1)
        return self.head(r).squeeze(-1)


def build(key, task, data):
    _, kind, arg = MODELS[key]
    pdim = 32 if task != "upos" else 0
    if kind in ("lstm", "lstm_fused"):
        enc = LstmWrap(arg, data["n_words"], data["n_upos"], pdim)
        enc.e.fused = kind == "lstm_fused"
    elif kind == "tf":
        enc = TfEncoder(data["n_words"], data["n_upos"], pdim, norm_first=arg == "pre")
    elif kind == "mingru":
        enc = MinGRUEncoder(data["n_words"], data["n_upos"], pdim, layers=arg)
    else:
        enc = HFWrap(*arg, data["n_upos"], pdim)
    return Model(enc, task, data["n_upos"])


# ---------------------------------------------------------------- data
_RAW = None


def raw_words():
    global _RAW
    if _RAW is None:
        _RAW = {s: [x["words"] for x in v] for s, v in load_treebank(TB).items()}
    return _RAW


def subwords(name, split):
    """Per sentence: (sub-word ids, index of each word's first sub-word); cached on disk."""
    path = ROOT / "data" / "cache" / f"sub_{name.replace('/', '_')}_{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    from transformers import AutoTokenizer
    kw = {"add_prefix_space": True} if "ModernBERT" in name else {}
    tok = AutoTokenizer.from_pretrained(name, **kw)
    out = []
    for words in raw_words()[split]:
        e = tok(words, is_split_into_words=True, truncation=True, max_length=512)
        first = [None] * len(words)
        for k, w in enumerate(e.word_ids()):
            if w is not None and first[w] is None:
                first[w] = k
        last = max(k for k in first if k is not None)
        out.append([e["input_ids"], [last if k is None else k for k in first]])
    path.write_text(json.dumps({"pad": tok.pad_token_id, "sents": out}))
    return json.loads(path.read_text())


def load(task, key):
    d = prepare(TB, "hard" if task == "edge_hard" else "random")
    kind, arg = MODELS[key][1:]
    if kind == "hf":
        for split in ("train", "dev", "test"):
            d[split]["sub"] = subwords(arg[0], split)
    return d


def batch_iter(split, task, bs, shuffle, rng):
    enc = split["enc"]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(groups)
    by_sent = {}
    if task != "upos":
        for r, si in enumerate(split["pairs"][:, 0]):
            by_sent.setdefault(int(si), []).append(r)
    for g in groups:
        rows = np.array([r for si in g for r in by_sent.get(si, [])], dtype=np.int64)
        if task == "upos" or len(rows):
            yield g, rows


def tensorize(split, task, sids, rows, dev):
    enc = [split["enc"][s] for s in sids]
    T = max(len(w) for w, _ in enc)
    W = torch.zeros(len(enc), T, dtype=torch.long)
    P = torch.zeros(len(enc), T, dtype=torch.long)
    for k, (w, p) in enumerate(enc):
        W[k, :len(w)], P[k, :len(p)] = torch.tensor(w), torch.tensor(p)
    b = {"W": W, "P": P, "n": torch.tensor([len(w) for w, _ in enc])}
    if "sub" in split:
        sub = [split["sub"]["sents"][s] for s in sids]
        S_len = max(len(ids) for ids, _ in sub)
        S = torch.full((len(sub), S_len), split["sub"]["pad"], dtype=torch.long)
        M = torch.zeros(len(sub), S_len, dtype=torch.long)
        F = torch.zeros(len(sub), T, dtype=torch.long)
        for k, (ids, first) in enumerate(sub):
            S[k, :len(ids)], M[k, :len(ids)] = torch.tensor(ids), 1
            F[k, :len(first)] = torch.tensor(first)
        b.update(S=S, M=M, F=F)
    if task != "upos":
        pos = {s: k for k, s in enumerate(sids)}
        pr = split["pairs"][rows]
        b.update(b=torch.tensor([pos[int(s)] for s in pr[:, 0]]), i=torch.from_numpy(pr[:, 1]),
                 j=torch.from_numpy(pr[:, 2]), y=torch.from_numpy(pr[:, 3]).float())
    return {k: v.to(dev) for k, v in b.items()}


def loss_and_correct(model, b, task):
    out = model(b)
    if task == "upos":
        mask = torch.arange(out.size(1), device=out.device)[None] < b["n"][:, None]
        y = b["P"][mask]
        logits = out[mask]
        return Fn.cross_entropy(logits, y), (logits.argmax(-1) == y).sum().item(), int(mask.sum())
    return (Fn.binary_cross_entropy_with_logits(out, b["y"]),
            ((out > 0) == (b["y"] > 0.5)).sum().item(), len(b["y"]))


@torch.no_grad()
def detail(model, split, task, dev, bs=64):
    """Per test item: correct (0/1) and the length of its sentence (pairs or tokens)."""
    model.eval()
    ok, lens = [], []
    for sids, rows in batch_iter(split, task, bs, False, None):
        b = tensorize(split, task, sids, rows, dev)
        out = model(b)
        if task == "upos":
            mask = torch.arange(out.size(1), device=dev)[None] < b["n"][:, None]
            ok.append((out.argmax(-1) == b["P"])[mask])
            lens.append(b["n"][:, None].expand_as(mask)[mask])
        else:
            ok.append((out > 0) == (b["y"] > 0.5))
            lens.append(b["n"][b["b"]])
    return torch.cat(ok).cpu().numpy(), torch.cat(lens).cpu().numpy()


@torch.no_grad()
def evaluate(model, split, task, dev, bs=64):
    model.eval()
    c = t = 0
    for sids, rows in batch_iter(split, task, bs, False, None):
        _, ci, ti = loss_and_correct(model, tensorize(split, task, sids, rows, dev), task)
        c, t = c + ci, t + ti
    return c / t


def optimizer(model, key, steps):
    kind, arg = MODELS[key][1:]
    if kind == "hf" and not arg[1]:  # fine-tune: 2e-5 encoder, 1e-3 rest, warm-up + decay
        enc = [p for n, p in model.named_parameters() if n.startswith("enc.m.")]
        rest = [p for n, p in model.named_parameters() if not n.startswith("enc.m.")]
        opt = torch.optim.AdamW([{"params": enc, "lr": 2e-5}, {"params": rest, "lr": 1e-3}])
        warm = max(1, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
        return opt, sched
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3), None


DETAIL = False  # True: rerun cached runs that lack per-item results (accuracy by length)


def epochs_for(key):
    kind, arg = MODELS[key][1:]
    return 3 if kind == "hf" and not arg[1] else 8


# ---------------------------------------------------------------- accuracy runs
def run_acc(task, key, seed, bs=32, detail_needed=None):
    path = OUT / "acc" / task / key / f"seed{seed}.json"
    need = DETAIL if detail_needed is None else detail_needed
    if path.exists() and (path.with_suffix(".npz").exists() or not need):
        return str(path), "cached"
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    dev = "cuda"
    d = load(task, key)
    model = build(key, task, d).to(dev)
    E = epochs_for(key)
    steps = E * sum(1 for _ in batch_iter(d["train"], task, bs, False, None))
    opt, sched = optimizer(model, key, steps)
    rng, best, t_train = random.Random(seed), (-1.0, None, -1), 0.0
    for ep in range(E):
        model.train()
        t0 = time.time()
        for sids, rows in batch_iter(d["train"], task, bs, True, rng):
            loss = loss_and_correct(model, tensorize(d["train"], task, sids, rows, dev), task)[0]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched:
                sched.step()
        torch.cuda.synchronize()
        t_train += time.time() - t0
        acc = evaluate(model, d["dev"], task, dev)
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    test = evaluate(model, d["test"], task, dev)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, lens = detail(model, d["test"], task, dev)
    np.savez_compressed(path.with_suffix(".npz"), correct=ok, sent_len=lens)
    path.write_text(json.dumps(dict(task=task, model=key, seed=seed, test_acc=test,
                                    dev_acc=best[0], best_epoch=best[2], epochs=E,
                                    train_seconds=t_train)))
    return str(path), f"test {test:.4f}"


# ---------------------------------------------------------------- efficiency
def params(model):
    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Embedding))
    return tot, trn, emb


def eff_one(key, task, bs=32, n_train=100):
    d = load(task, key)
    torch.manual_seed(0)
    model = build(key, task, d).cuda()
    tot, trn, emb = params(model)
    opt, _ = optimizer(model, key, 10**6)
    rng = random.Random(0)
    bt = list(batch_iter(d["train"], task, bs, True, rng))[:n_train + 10]
    bt = [tensorize(d["train"], task, s, r, "cuda") for s, r in bt]
    n_sent = sum(int(b["n"].numel()) for b in bt[10:])
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for k, b in enumerate(bt):
        if k == 10:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        loss = loss_and_correct(model, b, task)[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    train_sps = n_sent / (time.perf_counter() - t0)
    train_mem = (torch.cuda.max_memory_allocated() - base) / 2**20
    del bt, opt

    def infer(dev, bs_inf=64):
        model.to(dev).eval()
        test = d["test"]
        batches = [tensorize(test, task, s, r, dev)
                   for s, r in batch_iter(test, task, bs_inf, False, None)]
        with torch.no_grad():
            for b in batches:  # full untimed pass: cuDNN plans, Triton compiles per shape
                loss_and_correct(model, b, task)
            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated() if dev == "cuda" else 0
            t0 = time.perf_counter()
            for b in batches:
                loss_and_correct(model, b, task)
            if dev == "cuda":
                torch.cuda.synchronize()
        sps = len(test["enc"]) / (time.perf_counter() - t0)
        mem = (torch.cuda.max_memory_allocated() - base) / 2**20 if dev == "cuda" else None
        return sps, mem

    gpu_sps, gpu_mem = infer("cuda")
    cpu_sps, _ = infer("cpu")
    return dict(model=key, task=task, params=tot, trainable=trn, embedding_params=emb,
                train_sent_per_s=train_sps, train_peak_mb=train_mem,
                gpu_infer_sent_per_s=gpu_sps, gpu_infer_peak_mb=gpu_mem,
                cpu_infer_sent_per_s=cpu_sps)


@torch.no_grad()
def latency(key, lengths=(16, 64, 256, 512), reps=10):
    """Encoder only, batch 1, n input tokens (words for scratch models, sub-words for HF)."""
    d = prepare(TB, "random")
    model = build(key, "upos", d)
    rows = []
    for dev in ("cuda", "cpu"):
        enc = model.enc.to(dev).eval()
        for n in lengths:
            b = {"W": torch.randint(2, d["n_words"], (1, n), device=dev),
                 "P": torch.zeros(1, n, dtype=torch.long, device=dev),
                 "n": torch.tensor([n], device=dev),
                 "S": torch.randint(1000, 20000, (1, n), device=dev),
                 "M": torch.ones(1, n, dtype=torch.long, device=dev),
                 "F": torch.arange(n, device=dev)[None]}
            ts = []
            for k in range(reps + 1):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                enc(b)
                if dev == "cuda":
                    torch.cuda.synchronize()
                if k:
                    ts.append(time.perf_counter() - t0)
            rows.append(dict(model=key, device=dev, n=n, ms=1e3 * min(ts)))
    return rows


def run_eff(threads):
    torch.set_num_threads(threads)
    path = OUT / "eff.json"
    res = json.loads(path.read_text()) if path.exists() else {"eff": [], "latency": []}
    done = {(r["model"], r["task"]) for r in res["eff"]}
    lat_done = {r["model"] for r in res["latency"]}
    res["meta"] = dict(cpu_threads=threads, gpu=torch.cuda.get_device_name(0), train_bs=32,
                       infer_bs=64, precision="fp32")
    for key in MODELS:
        for task in ("edge_random", "upos"):
            if (key, task) not in done:
                res["eff"].append(eff_one(key, task))
                print(res["eff"][-1], flush=True)
                path.write_text(json.dumps(res, indent=1))
        if key not in lat_done and not key.endswith("_frozen"):  # frozen = same encoder
            res["latency"] += latency(key)
            path.write_text(json.dumps(res, indent=1))
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- report
FUSED_BASE = {"bilstm_fused": "bilstm", "fwd_fused": "fwd", "split_seam_fused": "split_seam",
              "fwd2_seam_fused": "fwd2_seam",
              **{f"{k}_fused": k for k in ["fwd_last", "fwd_k2", "fwd_k4", "fwd_k8", "meet_k2",
                                           "meet_k4", "meet_k8", "split_seam_win2",
                                           "fwd_last_win2", "meet_k2_win2", "bichunk_k2",
                                           "bichunk_k4"]}}


def acc_key(k):
    """Fused models are the same trained models; their accuracy is the base model's."""
    return FUSED_BASE.get(k, k)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    acc = {}
    for f in (OUT / "acc").glob("*/*/seed*.json"):
        r = json.loads(f.read_text())
        acc.setdefault((r["task"], r["model"]), []).append(r)
    effp = OUT / "eff.json"
    E = json.loads(effp.read_text()) if effp.exists() else {"eff": [], "latency": [], "meta": {}}
    eff = {(r["model"], r["task"]): r for r in E["eff"]}
    fa = lambda rs: (f"{100*np.mean([r['test_acc'] for r in rs]):.1f} "
                     f"({100*np.std([r['test_acc'] for r in rs]):.1f})") if rs else "–"
    L = ["# Encoder benchmark: accuracy, speed, memory, size",
         "_Generated by `python -m bidir.bench report`._\n",
         f"UD English EWT. Accuracy % = mean (s.d.) over seeds, test set at the best dev epoch. "
         f"Speed and memory measured one model at a time, fp32, GPU {E['meta'].get('gpu')}, "
         f"CPU {E['meta'].get('cpu_threads')} threads; training batch 32 sentences, inference "
         "batch 64. Pretrained encoders read the first sub-word of each word. Frozen encoders "
         "train only the head (and UPOS embedding). LSTM/Transformer models: 8 epochs, lr 1e-3; "
         "fine-tuned: 3 epochs, lr 2e-5 encoder / 1e-3 head.\n",
         "## Accuracy\n", "| encoder | edge, random neg. | edge, hard neg. | UPOS tagging | seeds |",
         "|---|---|---|---|---|"]
    for k, (lab, _, _) in MODELS.items():
        rs = [acc.get((t, acc_key(k)), []) for t in TASKS]
        L.append(f"| {lab} | " + " | ".join(fa(r) for r in rs) +
                 f" | {min(len(r) for r in rs)} |")
    for task in ("edge_random", "upos"):
        L += [f"\n## Size, speed and memory ({task})\n",
              "| encoder | params (M) | trainable (M) | non-embedding (M) | train sent/s | "
              "train peak MB | GPU infer sent/s | GPU infer peak MB | CPU infer sent/s | "
              "train s/epoch (acc runs) |", "|---" * 10 + "|"]
        for k, (lab, _, _) in MODELS.items():
            r = eff.get((k, task))
            rs = acc.get((task, acc_key(k)), [])
            ep = (f"{np.mean([x['train_seconds'] / x['epochs'] for x in rs]):.1f}"
                  if rs else "–")
            if r is None:
                L.append(f"| {lab} | " + " | ".join(["–"] * 8) + f" | {ep} |")
                continue
            L.append(f"| {lab} | {r['params']/1e6:.2f} | {r['trainable']/1e6:.2f} | "
                     f"{(r['params']-r['embedding_params'])/1e6:.2f} | "
                     f"{r['train_sent_per_s']:.0f} | {r['train_peak_mb']:.0f} | "
                     f"{r['gpu_infer_sent_per_s']:.0f} | {r['gpu_infer_peak_mb']:.0f} | "
                     f"{r['cpu_infer_sent_per_s']:.0f} | {ep} |")
    lat = {(r["model"], r["device"], r["n"]): r["ms"] for r in E["latency"]}
    ns = sorted({r["n"] for r in E["latency"]})
    if ns:
        L += ["\n## Latency, encoder only, batch 1 (ms; fastest of 10)\n",
              "Input length in tokens (words for LSTM/Transformer, sub-words for pretrained).\n",
              "| encoder | " + " | ".join(f"GPU {n}" for n in ns) + " | " +
              " | ".join(f"CPU {n}" for n in ns) + " |", "|---" * (2 * len(ns) + 1) + "|"]
        for k, (lab, _, _) in MODELS.items():
            kk = k.replace("_frozen", "_ft")
            if (kk, "cuda", ns[0]) not in lat:
                continue
            L.append(f"| {lab} | " + " | ".join(
                f"{lat[kk, dev, n]:.2f}" for dev in ("cuda", "cpu") for n in ns) + " |")
    par = ROOT / "results" / "parallel.json"
    if par.exists():
        P = {(r["device"], r["batch"], r["n"], r["variant"]): r["ms"]
             for r in json.loads(par.read_text())}
        vs = ["fwd", "full_seq", "full_cudnn", "split_seq", "split_par", "split_shared"]
        L += ["\n## Recurrent work only: sequential vs parallel halves (ms, `bidir/parallel.py`)\n",
              "Pre-embedded equal-length batches, no packing. split_par = the two halves on two "
              "CUDA streams (two CPU threads); split_shared = both halves in one LSTM call.\n",
              "| device | batch | words | " + " | ".join(vs) + " |", "|---" * (len(vs) + 3) + "|"]
        for dev, b, n in sorted({k[:3] for k in P}, key=lambda k: (k[0] != "cuda", k[1], k[2])):
            L.append(f"| {dev} | {b} | {n} | " + " | ".join(f"{P[dev, b, n, v]:.2f}" for v in vs)
                     + " |")
    # accuracy vs GPU throughput
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (task, etask) in zip(axes, [("edge_hard", "edge_random"), ("upos", "upos")]):
        for k, (lab, kind, _) in MODELS.items():
            if MODELS[k][1] == "lstm_fused":
                continue
            rs, r = acc.get((task, k)), eff.get((k, etask))
            if not rs or not r:
                continue
            x, y = r["gpu_infer_sent_per_s"], 100 * np.mean([q["test_acc"] for q in rs])
            ax.scatter(x, y, s=60 if k == "split_seam" else 30,
                       c="C3" if k == "split_seam" else ("C0" if kind == "hf" else "C7"))
            ax.annotate(lab, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("GPU inference, sentences/s (log)")
        ax.set_ylabel(f"{task} accuracy %")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "bench_tradeoff.png", dpi=150)
    L.append("\n![accuracy vs speed](bench_tradeoff.png)")
    (ROOT / "REPORT_bench.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["acc", "eff", "report"])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--detail", action="store_true", help="rerun runs without per-item results")
    a = ap.parse_args()
    if a.stage == "report":
        return report()
    if a.stage == "eff":
        return run_eff(a.threads)
    global DETAIL
    DETAIL = a.detail
    for t in a.tasks:  # build caches before forking
        prepare(TB, "hard" if t == "edge_hard" else "random")
    for name in HF.values():
        for split in ("train", "dev", "test"):
            subwords(name, split)
    jobs = [(t, m, s) for m in a.models if m not in FUSED_BASE for t in a.tasks for s in a.seeds]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(run_acc, *j, detail_needed=a.detail): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)}] {futs[f]} -> {f.result()[1]}", flush=True)


if __name__ == "__main__":
    main()
