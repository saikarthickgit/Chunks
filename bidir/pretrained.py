"""Rounds or bandwidth with a pretrained encoder: RoBERTa-base fine-tuned for head selection.

Same question as bidir/rounds.py (128 sign bits per chunk, sent in R = 1, 2 or 4 rounds), but the
chunk encoder is pretrained. Attention is restricted to the chunk (block-diagonal mask over
subwords; <s> and </s> attend only to each other, so they carry nothing across). A round is 12/R
layers: after it every chunk broadcasts a 128/R-bit message (mean of its words' states, first
subword per word), every word reads the other chunks' messages by attention (bidir/channel.py's
receiver) and what it read is added to the residual stream of all its subwords through a
zero-initialised projection, so fine-tuning starts from the unchanged pretrained model. Depth is
12 layers in every model, so R x 0 is the 1 x 0 model. Position ids depend only on the fixed word
grid and the chunk's own subwords (absolute subword positions would tell a chunk how many subwords
came before it). Results go to results/pretrained/ and appear in `python -m bidir.rounds report`.
Baselines (bidir/pt_checks.py): rx = "mean", every word receives the mean of the other chunks'
messages (CommNet's channel, same bits); fsn = K, K bottleneck tokens per chunk averaged across
chunks after every layer (Nagrani et al. 2021; unquantized).

    python -m bidir.pretrained train --L 2 4 --threads 2
"""
import argparse
import json
import pickle
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Parser, Quant, chunk_ids
from .data import ROOT, load_treebank
from .rounds import outdir, plan

LOAD = threading.Lock()  # from_pretrained is not thread-safe
PLM = {"en_ewt": "roberta-base", "en_gum": "roberta-base", "de_gsd": "xlm-roberta-base"}


def prepare(treebank="en_ewt"):
    """Per split: (subword ids, word of every subword (-1 = special), first subword per word,
    heads); same sentences in the same order as channel.prepare."""
    from transformers import AutoTokenizer
    cache = ROOT / "data" / "cache" / f"{treebank}_{PLM[treebank]}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    tok = AutoTokenizer.from_pretrained(PLM[treebank], add_prefix_space=True)
    d = {}
    for split, sents in load_treebank(treebank).items():
        d[split] = []
        for s in sents:
            e = tok(s["forms"], is_split_into_words=True)
            wid = [-1 if w is None else w for w in e.word_ids()]
            first = [wid.index(w) for w in range(len(s["forms"]))]
            d[split].append((e.input_ids, wid, first, s["heads"]))
    cache.write_bytes(pickle.dumps(d))
    return d


def batches(data, bs, rng=None, pad=1):
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    if rng:
        rng.shuffle(groups)
    for g in groups:
        S, T = max(len(data[i][0]) for i in g), max(len(data[i][2]) for i in g)
        ids, wid = torch.full((len(g), S), pad), torch.full((len(g), S), -2)  # -2 = padding
        first, Y = torch.zeros(len(g), T, dtype=torch.long), torch.full((len(g), T), -100)
        for k, i in enumerate(g):
            x, w, f, hd = data[i]
            ids[k, :len(x)], wid[k, :len(w)], first[k, :len(f)] = (torch.tensor(x),
                                                                   torch.tensor(w), torch.tensor(f))
            Y[k, :len(f)] = torch.tensor([T if h < 0 else h for h in hd])
        yield dict(g=g, ids=ids.cuda(), wid=wid.cuda(), first=first.cuda(), Y=Y.cuda(),
                   n=torch.tensor([len(data[i][2]) for i in g]).cuda())


class PtParser(nn.Module):
    read, score = Parser.read, Parser.score  # channel.py's receiver and biaffine scorer

    def __init__(self, c, plm, arc=256):
        super().__init__()
        from transformers import AutoModel
        self.c = c
        enc = AutoModel.from_pretrained(plm, add_pooling_layer=False)
        self.emb, self.layers = enc.embeddings, enc.encoder.layer
        H = enc.config.hidden_size
        self.drop = nn.Dropout(c.get("drop", 0.2))
        dim = H
        if c["kind"] != "full":
            self.where = nn.Embedding(64, 16)
            dim += 16
            if c["d"]:
                self.msg = Quant(H, c["d"], c["q"])
                self.mq, self.mk = nn.Linear(H, 32), nn.Linear(c["d"], 32)
                self.mv, self.off = nn.Linear(c["d"], 64), nn.Embedding(33, 32)
                dim += 64
                R = c.get("R", 1)
                for k in range(2, 1 if c.get("once") else R + 1):
                    setattr(self, f"msg_{k}", Quant(H, c["d"], c["q"]))
                    setattr(self, f"mq_{k}", nn.Linear(H, 32))
                    setattr(self, f"mk_{k}", nn.Linear(c["d"], 32))
                    setattr(self, f"mv_{k}", nn.Linear(c["d"], 64))
                    setattr(self, f"off_{k}", nn.Embedding(33, 32))
                self.inj = nn.ModuleList(nn.Linear(64, H) for _ in range(R - 1))
                if c.get("rx") == "mean":
                    self.read = self.read_mean
                for lin in self.inj:  # start from the unchanged pretrained stream
                    nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
        if c.get("fsn"):
            self.z = nn.Parameter(torch.randn(c["fsn"], H) * 0.02)
        mlp = lambda: nn.Sequential(nn.Linear(dim, arc), nn.ReLU(), nn.Dropout(0.2))
        self.dep, self.head = mlp(), mlp()
        self.root = nn.Parameter(torch.zeros(arc))
        self.U = nn.Parameter(torch.zeros(arc, arc))
        self.u = nn.Linear(arc, 1, bias=False)

    def read_mean(self, m, h, cid, C, alive, r):
        """CommNet's channel: the mean of the other chunks' messages, the same for every word of
        a chunk (no attention, no sender offset)."""
        other = alive[:, None, :] & (cid[..., None] != torch.arange(C, device=h.device))
        return (other / other.sum(-1, keepdim=True).clamp(min=1)) @ getattr(self, f"mv{r}")(m)

    def positions(self, sc):
        """Position ids from the word grid + offset inside the chunk: independent of other chunks.
        Specials are constants; <s> keeps RoBERTa's first position."""
        S, c = sc.size(1), self.c
        idx = torch.arange(S, device=sc.device)[None].expand(len(sc), -1)
        w = sc >= 0
        start = torch.full((len(sc), int(sc.max()) + 1), S, device=sc.device).scatter_reduce(
            1, sc.clamp(min=0), torch.where(w, idx, S), "amin")
        pos = 3 + sc.clamp(min=0) * c["L"] - c["o"] + idx - start.gather(1, sc.clamp(min=0))
        pos = torch.where(w, pos.clamp(max=513), 3)
        pos[:, 0] = 2
        return pos

    def features(self, b):
        c, ids, wid, first, n = self.c, b["ids"], b["wid"], b["first"], b["n"]
        T = first.size(1)
        valid = torch.arange(T, device=ids.device)[None] < n[:, None]
        cid, C = chunk_ids(c, n, T)
        cid = cid.contiguous()
        if c["kind"] == "full":
            sc = torch.where(wid >= 0, 0, wid)  # one chunk; specials see everything
            see = (sc[:, :, None] >= -1) & (sc[:, None, :] >= -1)
        else:  # subword -> chunk of its word; every word also sees <s> (position 0), which
            # like </s> sees only itself (</s> moves with sentence length, so it is not shared)
            sc = torch.where(wid >= 0, cid.gather(1, wid.clamp(min=0)), wid)
            see = (sc[:, :, None] == sc[:, None, :]) & (sc[:, :, None] >= 0)
            see[:, :, 0] |= sc >= 0
        see |= torch.eye(ids.size(1), dtype=torch.bool, device=ids.device)[None]
        mask = see[:, None]  # True = may attend
        member = ((cid[:, None, :] == torch.arange(C, device=ids.device)[None, :, None]) &
                  valid[:, None, :]).float()  # (B, C, T)
        cnt = member.sum(-1)
        alive = cnt > 0
        words = lambda h: h.gather(1, first[..., None].expand(-1, -1, h.size(-1)))
        R = c.get("R", 1)
        per, ctx, send = len(self.layers) // R, None, c["kind"] != "full" and c.get("d")
        h = self.emb(input_ids=ids, position_ids=None if c["kind"] == "full" else self.positions(sc))
        if c.get("fsn"):
            return self.fsn_features(h, sc, see, cid, C, alive, words)
        for g in range(R):
            for layer in self.layers[g * per:(g + 1) * per]:
                h = layer(h, attention_mask=mask)[0]
            if send and (g == 0 or not c.get("once")):
                hw = words(h)
                m = (self.msg if g == 0 else getattr(self, f"msg_{g + 1}"))(
                    member @ hw.float() / cnt.clamp(min=1)[..., None])
                ctx = self.read(m, hw.float(), cid, C, alive, "" if g == 0 else f"_{g + 1}")
            if send and g < R - 1 and (g == 0 or not c.get("once")):
                cs = ctx.gather(1, wid.clamp(min=0)[..., None].expand(-1, -1, ctx.size(-1)))
                h = h + self.inj[g](self.drop(cs * (wid >= 0)[..., None]))
        hw = words(h).float()
        if c["kind"] == "full":
            return self.drop(hw)
        feats = [hw, self.where(cid.clamp(max=63))] + ([ctx] if c["d"] else [])
        return self.drop(torch.cat(feats, -1))

    def fsn_features(self, h, sc, see, cid, C, alive, words):
        """Bottleneck tokens: K per chunk, attended by that chunk, averaged across chunks after
        every layer; float tokens, so the only limit is their number."""
        B, S, K = len(h), h.size(1), self.c["fsn"]
        zc = torch.arange(C, device=h.device).repeat_interleave(K)[None].expand(B, -1)
        sz = torch.cat([sc, zc], 1)
        mask = (sz[:, :, None] == sz[:, None, :]) & (sz[:, :, None] >= 0)
        mask[:, :, 0] |= sz >= 0
        mask[:, :S, :S] |= see
        mask |= torch.eye(S + C * K, dtype=torch.bool, device=h.device)[None]
        z = self.z[None].repeat(B, C, 1)
        wt = alive.float()[:, :, None, None]
        for layer in self.layers:
            out = layer(torch.cat([h, z.to(h.dtype)], 1), attention_mask=mask[:, None])[0]
            h, z = out[:, :S], out[:, S:].view(B, C, K, -1)
            z = ((z * wt).sum(1, keepdim=True) / wt.sum(1, keepdim=True).clamp(min=1))
            z = z.expand(-1, C, -1, -1).flatten(1, 2)
        return self.drop(torch.cat([words(h).float(), self.where(cid.clamp(max=63))], -1))

    def forward(self, b):
        return self.score(self.features(b).float(), b["n"])


def run(name, seed, cfg, treebank="en_ewt", epochs=15, patience=4, bs=32, lr=2e-5,
        head_lr=1e-3, warmup=500, root=None):
    path = (root or outdir("uas", treebank, name)) / name / f"seed{seed}.npz"
    if path.exists():
        return "cached"
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    d = prepare(treebank)
    with LOAD:
        model = PtParser(cfg, PLM[treebank]).cuda()
    enc = set(model.emb.parameters()) | set(model.layers.parameters())
    opt = torch.optim.AdamW([{"params": list(enc), "lr": lr},
                             {"params": [p for p in model.parameters() if p not in enc],
                              "lr": head_lr}], weight_decay=0.01)
    total = epochs * ((len(d["train"]) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / (total - warmup))))
    rng, best, t0 = random.Random(seed), (-1.0, None, -1), time.time()

    @torch.no_grad()
    def predict(split):
        model.eval()
        out = {k: [] for k in ("sid", "dep", "n", "gold", "pred")}
        for b in batches(d[split], 128):
            with torch.autocast("cuda", torch.bfloat16):
                S = model(b)
            T = S.size(1)
            valid = b["Y"] != -100
            bi, ti = valid.nonzero(as_tuple=True)
            gold, pr = b["Y"][bi, ti], S.argmax(-1)[bi, ti]
            for k, v in (("sid", np.array(b["g"])[bi.cpu().numpy()]), ("dep", ti.cpu()),
                         ("n", b["n"][bi].cpu()), ("gold", torch.where(gold == T, -1, gold).cpu()),
                         ("pred", torch.where(pr == T, -1, pr).cpu())):
                out[k].append(np.asarray(v))
        out = {k: np.concatenate(v) for k, v in out.items()}
        return out, float((out["gold"] == out["pred"]).mean())

    for ep in range(epochs):
        model.train()
        for b in batches(d["train"], bs, rng):
            with torch.autocast("cuda", torch.bfloat16):
                S = model(b)
            loss = Fn.cross_entropy(S.flatten(0, 1), b["Y"].flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        acc = predict("dev")[1]
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        if ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    out, test = predict("test")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    path.with_suffix(".json").write_text(json.dumps(dict(
        task="uas", treebank=treebank, name=name, cfg=cfg, seed=seed, plm=PLM[treebank], lr=lr,
        test_acc=test, dev_acc=best[0], best_epoch=best[2], epochs_run=ep + 1,
        seconds=time.time() - t0)))
    return f"test {test:.4f}"


def share_gpu(gb, f):
    """Cap this process at gb GB, so that running out hits this job and not others on the GPU, and
    wrap f to retry when it does."""
    torch.cuda.set_per_process_memory_fraction(gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)

    def g(j):
        while True:
            try:
                return f(j)
            except torch.OutOfMemoryError:
                print(f"out of GPU memory, retrying {j}", flush=True)
                torch.cuda.empty_cache()
                time.sleep(60)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train"])
    ap.add_argument("--treebank", default="en_ewt")
    ap.add_argument("--L", nargs="+", type=int, default=[2, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gpu-gb", type=float, default=10)
    a = ap.parse_args()
    prepare(a.treebank)
    P = plan(a.L, "pt")
    jobs = [(nm, s) for s in a.seeds for nm in P]
    f = share_gpu(a.gpu_gb, lambda j: (j, run(*j, P[j[0]], a.treebank, a.epochs)))
    with ThreadPoolExecutor(a.threads) as ex:
        for k, (j, r) in enumerate(ex.map(f, jobs), 1):
            print(f"[{k}/{len(jobs)}] {j} -> {r}", flush=True)


if __name__ == "__main__":
    main()
