"""How much must cross a chunk boundary? Bandwidth, dependency structure and adaptive requests
on real tasks (UD English EWT).

Each sentence is cut into chunks; one BiLSTM reads inside every chunk (unlimited local
computation), so within-chunk context is complete and only what crosses a boundary is limited.
  half p      two chunks [0, s), [s, n), s = round(p*n)  (Alice and Bob)
  block L o   chunks of L words, chunk of word t = (t + o) // L  (o shifts the grid: same model,
              different arcs cross)
Tasks: uas  head selection, biaffine scorer over all words + ROOT, unlabeled attachment score
       edge the paper's edge-existence test with hard negatives, MLP on cmp(a, b)
As in the edge test, the scorer compares two token states; what is limited is how much each
state knows about other chunks.

1. Bandwidth.  Every chunk broadcasts one message: d numbers at q bits each (q = 1 sign, q > 1
   uniform levels, straight-through gradients), exactly d*q bits. q = 0 sends d float32 numbers
   (counted as 32 bits each, but continuous). A word reads the other chunks' messages with
   attention (receiver-side computation, no extra communication).
2. Dependency structure.  Per-arc results are saved (chunk of every word), so crossing arcs can be
   compared with within-chunk arcs at equal arc length and sentence length, and the same arcs
   under a shifted grid.
3. Adaptive requests.  A word may send a 16-bit query (plus its chunk index); the other chunks
   answer with one attention read over their states (biased by relative chunk offset), quantized
   to 32 bits: 48 bits per request. Variants: 128-bit reply, float query and reply. Who asks:
     learned  a router on the word's own state, top r of the batch's words (straight-through on
              the router score, Mixture-of-Depths style); at test a threshold calibrated on dev
     random   every word with probability r
     near     the round(r*n) words nearest a boundary (a local attention window across it)
     all      every word (dense attention across chunks)

    python -m bidir.channel acc --jobs 1
    python -m bidir.channel report
"""
import argparse
import functools
import json
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import ROOT, Vocab, load_treebank
from .encoders import Head, cmp

OUT = ROOT / "results" / "channel"
QBITS, RBITS = 16, 32  # request: query bits, reply bits
BITS = [0, 1, 4, 16, 64, 256]  # sign-bit messages swept at every chunking
LS = [2, 4, 8, 16]


def prepare(treebank="en_ewt"):
    cache = ROOT / "data" / "cache" / f"{treebank}_heads.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    tb = load_treebank(treebank)
    vocab = Vocab(tb["train"])
    d = {"n_words": len(vocab.w) + 2, "n_upos": len(vocab.p) + 1}
    for split, sents in tb.items():
        d[split] = [(*vocab.encode(s), s["heads"]) for s in sents]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(d))
    return d


# ---------------------------------------------------------------- configs
def cfg_name(c):
    if c.get("enc") in ("tf", "pt"):
        return c["enc"] + "_" + cfg_name({k: v for k, v in c.items() if k != "enc"})
    if c["kind"] == "full":
        return "full"
    ch = f"half{c['p']}" if c["kind"] == "half" else f"L{c['L']}o{c['o']}"
    name = f"{ch}_d{c['d']}q{c['q']}"
    if c.get("policy"):
        name += f"_{c['policy']}{c['rate']}"
        if (c.get("qb", QBITS), c.get("rb", RBITS)) != (QBITS, RBITS):
            name += f"_qb{c['qb']}rb{c['rb']}"
    name += "_sup" if c.get("sup") else ""
    name += f"_rx{c['rx']}" if c.get("rx") else f"_fsn{c['fsn']}" if c.get("fsn") else ""
    if c.get("R", 1) > 1:
        return name + f"_R{c['R']}" + ("once" if c.get("once") else "")
    return name + ("_r2" if c.get("rounds") == 2 else "_reread" if c.get("reread") else "")


def configs():
    """name -> config for every run in the plan (experiment tag in 'exp')."""
    half = lambda p, d, q, exp: dict(kind="half", p=p, d=d, q=q, exp=exp)
    blk = lambda L, d, q, exp, o=0: dict(kind="block", L=L, o=o, d=d, q=q, exp=exp)
    C = [dict(kind="full", exp=1)]
    C += [half(0.5, b, 1, 1) for b in BITS] + [blk(L, b, 1, 1) for L in LS for b in BITS]
    C += [blk(4, d, q, 1) for d in (4, 16) for q in (0, 2, 4, 8)]  # q = 0: float32
    C += [blk(4, d, 0, 1) for d in (1, 64)]
    C += [half(p, b, 1, 2) for p in (0.3, 0.7) for b in (0, 16)]
    C += [blk(L, b, 1, 2, L // 2) for L in LS for b in (0, 16)]
    for pol in ("learned", "random", "near"):
        C += [dict(blk(4, 0, 1, 3), policy=pol, rate=r) for r in (0.05, 0.1, 0.2, 0.4)]
    C += [dict(blk(4, 0, 1, 3), policy="all", rate=1.0)]
    C += [dict(blk(4, 0, 1, 3), policy="all", rate=1.0, qb=qb, rb=rb)
          for qb, rb in ((16, 128), (0, 0))]  # reply size; float query and reply
    return {cfg_name(c): c for c in C}


def chunk_ids(c, n, T):
    """Chunk of every position (B, T) and the number of chunks C (ids 0..C-1, some empty)."""
    tok = torch.arange(T, device=n.device)[None]
    if c["kind"] == "full":
        return torch.zeros_like(tok).expand(len(n), -1), 1
    if c["kind"] == "half":
        s = (n.float() * c["p"]).round().long().clamp(min=1).minimum(n - 1).clamp(min=1)
        return (tok >= s[:, None]).long(), 2
    return ((tok + c["o"]) // c["L"]).expand(len(n), -1), (T - 1 + c["o"]) // c["L"] + 1


def chunk_ids_np(c, t, n):
    """Same as chunk_ids for numpy arrays of positions t in sentences of length n."""
    if c["kind"] == "full":
        return np.zeros_like(t)
    if c["kind"] == "half":
        s = np.minimum(np.round(n * c["p"]).clip(1, None), n - 1).clip(1, None)
        return (t >= s).astype(int)
    return (t + c["o"]) // c["L"]


# ---------------------------------------------------------------- model
class Quant(nn.Module):
    """d numbers at q bits each (q = 0: float32)."""

    def __init__(self, d_in, d, q):
        super().__init__()
        self.q, self.proj = q, nn.Linear(d_in, d)

    def forward(self, h):
        z = self.proj(h)
        if self.q == 0:
            return z
        if self.q == 1:
            soft = torch.tanh(z)
            return soft + (torch.where(z >= 0, 1.0, -1.0) - soft).detach()
        u, L = torch.sigmoid(z), 2 ** self.q - 1
        return 2 * (u + (torch.round(u * L) / L - u).detach()) - 1


def bilstm_chunks(lstm, x, n, cid, C):
    """One BiLSTM inside every chunk -> states at their positions (B,T,2H) and every chunk's
    summary [fwd end; bwd end] (B,C,2H), zeros for empty chunks."""
    B, T, E = x.shape
    tok = torch.arange(T, device=x.device)[None]
    valid = tok < n[:, None]
    cc = torch.arange(C, device=x.device)
    member = (cid[:, None, :] == cc[None, :, None]) & valid[:, None, :]  # (B, C, T)
    lens = member.sum(-1)
    start = torch.where(member, tok[:, None], T).min(-1).values.clamp(max=T - 1)
    Lm = int(lens.max())
    k = torch.arange(Lm, device=x.device)
    idx = (start[..., None] + k).clamp(max=T - 1)  # chunks are contiguous
    ok = k < lens[..., None]
    seg = x.gather(1, idx.view(B, -1, 1).expand(-1, -1, E)).view(B * C, Lm, E)
    L = lens.view(-1).clamp(min=1)
    out, (hn, _) = lstm(pack_padded_sequence(seg, L.cpu(), batch_first=True,
                                             enforce_sorted=False))
    out = pad_packed_sequence(out, batch_first=True, total_length=Lm)[0].view(B, C, Lm, -1)
    H = out.size(-1)
    full = out.new_zeros(B, T + 1, H)
    dest = torch.where(ok, idx, T).view(B, -1, 1).expand(-1, -1, H)
    full.scatter_(1, dest, out.view(B, -1, H))
    summ = torch.cat([hn[0], hn[1]], -1).view(B, C, H) * (lens > 0)[..., None]
    return full[:, :T], summ, lens > 0


class Parser(nn.Module):
    def __init__(self, n_words, n_upos, c, task="uas", hidden=128, arc=256):
        super().__init__()
        self.c, self.task = c, task
        self.wemb = nn.Embedding(n_words, 100, padding_idx=0)
        self.pemb = nn.Embedding(n_upos, 32, padding_idx=0)
        self.drop = nn.Dropout(c.get("drop", 0.33))  # embeddings, states, every message
        H = 2 * hidden
        tf = c.get("enc") == "tf"
        if tf:  # 8 pre-norm layers, attention only inside the chunk; round = 8/R layers
            self.inp, self.norm = nn.Linear(132, H), nn.LayerNorm(H)
            self.tf = nn.ModuleList(nn.TransformerEncoderLayer(H, 4, 2 * H, 0.1, batch_first=True,
                                                               norm_first=True)
                                    for _ in range(c.get("layers", 8)))
            self.inj = nn.ModuleList(nn.Linear(64, H) for _ in range(c.get("R", 1) - 1)
                                     if c.get("d"))  # what arrived, added to the residual
        else:
            self.lstm = nn.LSTM(132, hidden, batch_first=True, bidirectional=True)
        dim = H
        if c["kind"] != "full":
            self.where = nn.Embedding(64, 16)  # a chunk knows its own index
            dim += 16
            if c["d"]:
                self.msg = Quant(H, c["d"], c["q"])
                self.mq, self.mk = nn.Linear(H, 32), nn.Linear(c["d"], 32)
                self.mv, self.off = nn.Linear(c["d"], 64), nn.Embedding(33, 32)
                dim += 64
                if c.get("rounds") == 2:  # a second message after re-reading
                    self.msg2 = Quant(H, c["d"], c["q"])
                    self.mq2, self.mk2 = nn.Linear(H, 32), nn.Linear(c["d"], 32)
                    self.mv2, self.off2 = nn.Linear(c["d"], 64), nn.Embedding(33, 32)
                if c.get("sup"):  # supervised selection: the message must say which of the
                    self.aux = nn.Linear(c["d"], 2 * c["L"])  # chunk's words link left/right
            if c.get("policy"):  # qb / rb bits per query / reply (0: 64 float32 numbers)
                qb, rb = c.get("qb", QBITS), c.get("rb", RBITS)
                self.query = Quant(H, qb or 64, 1 if qb else 0)
                self.qk = nn.Linear(qb or 64, 64)
                self.key, self.val = nn.Linear(H, 64), nn.Linear(H, H)
                self.obias = nn.Embedding(33, 1)  # attention bias by relative chunk offset
                self.reply = Quant(H, rb or 64, 1 if rb else 0)
                self.router = nn.Linear(H, 1)
                self.register_buffer("thr", torch.zeros(()))
                dim += rb or 64
        if c.get("reread"):  # second BiLSTM re-reads the chunk with what was received
            self.lstm2 = nn.LSTM(H + (64 if c["d"] else 0), hidden, batch_first=True,
                                 bidirectional=True)
        R = c.get("R", 1)  # R encoder passes; pass k > 1 re-reads the chunk with what arrived
        self.lstms = nn.ModuleList(nn.LSTM(H + (64 if c.get("d") else 0), hidden, batch_first=True,
                                           bidirectional=True) for _ in range(0 if tf else R - 1))
        if c.get("d") and not c.get("once"):  # a new message after every pass ("once": first only)
            for k in range(2, R + 1):
                setattr(self, f"msg_{k}", Quant(H, c["d"], c["q"]))
                setattr(self, f"mq_{k}", nn.Linear(H, 32))
                setattr(self, f"mk_{k}", nn.Linear(c["d"], 32))
                setattr(self, f"mv_{k}", nn.Linear(c["d"], 64))
                setattr(self, f"off_{k}", nn.Embedding(33, 32))
        if task == "edge":  # the paper's pair head on cmp(a, b)
            self.pair = Head(4 * dim, 1)
            return
        if task == "upos":  # tagging from words only (bidir/tagging.py): per-token classifier
            self.tag = nn.Sequential(nn.Linear(dim, arc), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(arc, n_upos))
            return
        mlp = lambda: nn.Sequential(nn.Linear(dim, arc), nn.ReLU(), nn.Dropout(0.2))
        self.dep, self.head = mlp(), mlp()
        self.root = nn.Parameter(torch.zeros(arc))
        self.U = nn.Parameter(torch.zeros(arc, arc))
        self.u = nn.Linear(arc, 1, bias=False)

    def select(self, h, cid, n, valid):
        """Which words send a request (B,T) in {0,1}, and the straight-through gate."""
        pol, r = self.c["policy"], self.c["rate"]
        if pol == "all":
            return valid.float(), None
        if pol == "random":
            return ((torch.rand(valid.shape, device=h.device) < r) & valid).float(), None
        if pol == "near":
            T = h.size(1)
            tok = torch.arange(T, device=h.device)[None].float()
            edge = (cid[:, 1:] != cid[:, :-1]) & valid[:, 1:]  # boundary between t and t+1
            b = torch.where(edge, tok[:, :-1] + 0.5, torch.tensor(1e6, device=h.device))
            dist = (tok[..., None] - b[:, None, :]).abs().min(-1).values
            dist = dist + 1e-3 * tok  # ties: earlier word first
            dist = torch.where(valid, dist, torch.full_like(dist, 1e9))
            rank = dist.argsort(1).argsort(1)
            return ((rank < (r * n.float()).round()[:, None]) & valid).float(), None
        score = self.router(h).squeeze(-1)
        if self.training:  # top r of the batch's words
            k = max(1, int(round(r * int(valid.sum()))))
            thr = score[valid].topk(k).values[-1]
        else:
            thr = self.thr
        sel = ((score >= thr) & valid).float()
        g = torch.sigmoid(score)
        self._score = score
        return sel, sel + g - g.detach()

    def forward(self, W, P, n, pairs=None):
        """uas: (B, T, T+1) arc scores. edge: logits of pairs = (b, i, j)."""
        h = self.features(W, P, n)
        if self.task == "edge":
            b, i, j = pairs
            return self.pair(cmp(h[b, i], h[b, j])).squeeze(-1)
        if self.task == "upos":
            return self.tag(h)
        return self.score(h, n)

    def features(self, W, P, n):
        if self.training:  # word dropout: replace 25% of words by UNK
            wd = self.c.get("wdrop", 0.25)
            W = torch.where((torch.rand(W.shape, device=W.device) < wd) & (W > 1), 1, W)
        x = self.drop(torch.cat([self.wemb(W), self.pemb(P)], -1))
        B, T = W.shape
        valid = torch.arange(T, device=W.device)[None] < n[:, None]
        cid, C = chunk_ids(self.c, n, T)
        cid = cid.contiguous()
        if self.c.get("enc") == "tf":
            return self.tf_features(x, valid, cid, C)
        h, summ, alive = bilstm_chunks(self.lstm, x, n, cid, C)
        self._sel, self._summ, self._cid, self._alive = None, summ, cid, alive
        if self.c["kind"] == "full":
            return self.drop(h)
        feats = [h, self.where(cid.clamp(max=63))]
        if self.c["d"]:  # broadcast: every chunk's message, read by attention
            m = self.msg(summ)  # (B, C, d): what crosses
            self._msg, self._cid, self._alive = m, cid, alive
            ctx = self.read(m, h, cid, C, alive, "")
        if self.c.get("reread"):  # round 2: re-read the chunk knowing what was received
            x2 = self.drop(torch.cat([h, ctx], -1)) if self.c["d"] else self.drop(h)
            h, summ2, _ = bilstm_chunks(self.lstm2, x2, n, cid, C)
            if self.c.get("rounds") == 2:  # and send a second message
                ctx = self.read(self.msg2(summ2), h, cid, C, alive, "2")
        self._rounds = [(h, ctx if self.c["d"] else None)]  # features after every pass
        for k, lstm in enumerate(self.lstms, 2):
            x2 = self.drop(torch.cat([h, ctx], -1)) if self.c["d"] else self.drop(h)
            h, summ, _ = bilstm_chunks(lstm, x2, n, cid, C)
            if self.c["d"] and not self.c.get("once"):
                ctx = self.read(getattr(self, f"msg_{k}")(summ), h, cid, C, alive, f"_{k}")
            self._rounds.append((h, ctx if self.c["d"] else None))
        feats[0] = h
        if self.c["d"]:
            feats.append(ctx)
        if self.c.get("policy"):  # requests: query out, one attention read back
            sel, gate = self.select(h, cid, n, valid)
            q = self.qk(self.query(h))  # QBITS bits cross
            off = (cid[:, None, :] - cid[:, :, None]).clamp(-16, 16) + 16
            att = q @ self.key(h).transpose(1, 2) / 8.0 + self.obias(off).squeeze(-1)
            other = (cid[:, :, None] != cid[:, None, :]) & valid[:, None, :]
            att = att.masked_fill(~other, -1e9).softmax(-1)
            rep = self.reply(att @ self.val(h))  # computed on the other side, RBITS bits back
            feats.append(rep * (gate if gate is not None else sel)[..., None])
            self._sel = sel
        return self.drop(torch.cat(feats, -1))

    def tf_features(self, x, valid, cid, C):
        c, T = self.c, x.size(1)
        H = self.norm.normalized_shape[0]
        k = torch.arange(0, H, 2, device=x.device) / H
        t = torch.arange(T, device=x.device)[:, None] / 10000 ** k
        h = self.inp(x) + torch.cat([t.sin(), t.cos()], -1)  # sinusoidal positions
        eye = torch.eye(T, dtype=torch.bool, device=x.device)[None]
        block = ~((cid[:, :, None] == cid[:, None, :]) & valid[:, None, :]) & ~eye
        mask = block.repeat_interleave(self.tf[0].self_attn.num_heads, 0)  # True = cannot see
        member = ((cid[:, None, :] == torch.arange(C, device=x.device)[None, :, None]) &
                  valid[:, None, :]).float()  # (B, C, T)
        cnt = member.sum(-1)
        alive = cnt > 0
        pool = lambda h: member @ h / cnt.clamp(min=1)[..., None]  # chunk summary: mean state
        R = c.get("R", 1)
        per, ctx, send = len(self.tf) // R, None, c["kind"] != "full" and c.get("d")
        self._rounds = []
        for g in range(R):
            for layer in self.tf[g * per:(g + 1) * per]:
                h = layer(h, src_mask=mask)
            if send and (g == 0 or not c.get("once")):
                hn = self.norm(h)
                m = (self.msg if g == 0 else getattr(self, f"msg_{g + 1}"))(pool(hn))
                if g == 0:
                    self._msg = m
                ctx = self.read(m, hn, cid, C, alive, "" if g == 0 else f"_{g + 1}")
                if g < R - 1:
                    h = h + self.inj[g](self.drop(ctx))
            self._rounds.append((self.norm(h), ctx))
        h = self.norm(h)
        self._sel, self._summ, self._cid, self._alive = None, pool(h), cid, alive
        if c["kind"] == "full":
            return self.drop(h)
        feats = [h, self.where(cid.clamp(max=63))] + ([ctx] if c["d"] else [])
        return self.drop(torch.cat(feats, -1))

    def read(self, m, h, cid, C, alive, r):
        """Each word reads the other chunks' messages m (B, C, d) by attention (receiver side)."""
        mq, mk, mv, offe = (getattr(self, f"{k}{r}") for k in ("mq", "mk", "mv", "off"))
        ar = torch.arange(C, device=h.device)
        off = (ar[None, :] - cid[..., None]).clamp(-16, 16) + 16
        a = (mq(h)[:, :, None, :] * (mk(m)[:, None] + offe(off))).sum(-1)
        other = alive[:, None, :] & (cid[..., None] != ar)
        a = a.masked_fill(~other, -1e9).softmax(-1) * other.any(-1, keepdim=True)
        return a @ mv(m)

    def score(self, h, n):
        """(B, T, T+1) arc scores: dependent t, head u (index T = ROOT)."""
        B, T, _ = h.shape
        dep = self.dep(h)
        hd = torch.cat([self.head(h), self.root.expand(B, 1, -1)], 1)
        S = dep @ self.U @ hd.transpose(1, 2) + self.u(hd).transpose(1, 2)
        cand = torch.arange(T + 1, device=h.device)[None]
        ok = (cand < n[:, None]) | (cand == T)
        ok = ok[:, None, :] & (cand[:, :, None] != cand[:, None, :])[:, :T, :]  # no self-loop
        return S.masked_fill(~ok, -1e9)


# ---------------------------------------------------------------- data
@functools.lru_cache(None)
def load(task, treebank="en_ewt"):
    d = prepare(treebank)
    if task == "edge":  # same sentences and vocabulary as bidir.edge (hard negatives)
        from .edge import prepare as edge_prepare
        e = edge_prepare(treebank, "hard")
        d = dict(d, pairs={s: e[s]["pairs"] for s in ("train", "dev", "test")})
    return d


def batches(d, split, task, bs, rng=None):
    data = d[split]
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    if rng:
        rng.shuffle(groups)
    if task == "edge":
        pairs = d["pairs"][split]
        by_sent = {}
        for r, si in enumerate(pairs[:, 0]):
            by_sent.setdefault(int(si), []).append(r)
    for g in groups:
        T = max(len(data[i][0]) for i in g)
        W, P = torch.zeros(len(g), T, dtype=torch.long), torch.zeros(len(g), T, dtype=torch.long)
        Y = torch.full((len(g), T), -100, dtype=torch.long)
        for k, i in enumerate(g):
            w, p, hd = data[i]
            if task == "upos":  # gold tags become the target; the tag input stays 0 (padding)
                W[k, :len(w)], Y[k, :len(w)] = torch.tensor(w), torch.tensor(p)
                continue
            W[k, :len(w)], P[k, :len(w)] = torch.tensor(w), torch.tensor(p)
            Y[k, :len(w)] = torch.tensor([T if x < 0 else x for x in hd])
        b = dict(g=g, W=W.cuda(), P=P.cuda(), n=torch.tensor([len(data[i][0]) for i in g]).cuda(),
                 Y=Y.cuda())
        if task == "edge":
            rows = np.array([r for si in g for r in by_sent.get(si, [])])
            if not len(rows):
                continue
            pos = {s: k for k, s in enumerate(g)}
            pr = pairs[rows]
            b.update(rows=rows, pairs=(torch.tensor([pos[int(s)] for s in pr[:, 0]]).cuda(),
                                       torch.from_numpy(pr[:, 1]).cuda(),
                                       torch.from_numpy(pr[:, 2]).cuda()),
                     y=torch.from_numpy(pr[:, 3]).float().cuda())
        yield b


def step(model, b):
    """loss, correct, total"""
    if model.task == "edge":
        z = model(b["W"], b["P"], b["n"], b["pairs"])
        return Fn.binary_cross_entropy_with_logits(z, b["y"]), \
            ((z > 0).float() == b["y"]).sum().item(), len(z)
    S, Y = model(b["W"], b["P"], b["n"]), b["Y"]
    m = Y != -100
    loss = Fn.cross_entropy(S.flatten(0, 1), Y.flatten())
    if model.c.get("sup") and model.training:
        tgt, ok = outside_targets(Y, b["n"], model._cid, model._msg.size(1), model.c)
        z = model.aux(model._msg).view(*tgt.shape)
        loss = loss + Fn.binary_cross_entropy_with_logits(z[ok], tgt[ok])
    return loss, ((S.argmax(-1) == Y) & m).sum().item(), m.sum().item()


def outside_targets(Y, n, cid, C, c):
    """Per chunk and slot k (word (t + o) % L): does the word have an arc (as head or dependent)
    to an earlier / a later chunk? -> targets (B, C, L, 2), mask of real words (B, C, L)."""
    B, T = Y.shape
    L = c["L"]
    valid = torch.arange(T, device=Y.device)[None] < n[:, None]
    has = (Y >= 0) & (Y < T) & valid  # non-ROOT arcs t -> head Y[t]
    hd = torch.where(has, Y, 0)
    ch = cid.gather(1, hd)
    out = torch.zeros(B, T, 2, device=Y.device)
    left, right = (has & (ch < cid)).float(), (has & (ch > cid)).float()
    out[..., 0] += left  # dependent side
    out[..., 1] += right
    out[..., 0].scatter_add_(1, hd, right)  # head side: dependent lies to its right
    out[..., 1].scatter_add_(1, hd, left)
    slot = ((torch.arange(T, device=Y.device)[None] + c["o"]) % L).expand(B, -1)
    tgt = torch.zeros(B, C, L, 2, device=Y.device)
    ok = torch.zeros(B, C, L, dtype=torch.bool, device=Y.device)
    bi, ti = valid.nonzero(as_tuple=True)
    tgt[bi, cid[bi, ti], slot[bi, ti]] = (out[bi, ti] > 0).float()
    ok[bi, cid[bi, ti], slot[bi, ti]] = True
    return tgt, ok


@torch.no_grad()
def calibrate(model, d):
    """Router threshold so that a fraction `rate` of dev tokens send a request."""
    if model.c.get("policy") != "learned":
        return
    model.eval()
    model.thr.fill_(-1e9)
    scores = []
    for b in batches(d, "dev", "uas", 256):
        model.features(b["W"], b["P"], b["n"])
        valid = torch.arange(b["W"].size(1), device="cuda")[None] < b["n"][:, None]
        scores.append(model._score[valid])
    model.thr.fill_(torch.quantile(torch.cat(scores).float(), 1 - model.c["rate"]))


@torch.no_grad()
def evaluate(model, d, split):
    model.eval()
    c = t = 0
    for b in batches(d, split, model.task, 256):
        _, ci, ti = step(model, b)
        c, t = c + ci, t + ti
    return c / t


@torch.no_grad()
def detail(model, d):
    """Per-token rows (uas: every word as a dependent; edge: every test pair)."""
    model.eval()
    out = {}
    add = lambda **kw: [out.setdefault(k, []).append(np.asarray(v)) for k, v in kw.items()]
    for b in batches(d, "test", model.task, 256):
        W, n, T = b["W"], b["n"], b["W"].size(1)
        valid = torch.arange(T, device="cuda")[None] < n[:, None]
        h_sel = lambda: (model._sel if model._sel is not None else torch.zeros_like(W).float())
        if model.task == "edge":
            bi, i, j = b["pairs"]
            z = model(W, b["P"], n, b["pairs"])
            sel = h_sel()
            add(sent_sid=b["g"], sent_n=n.cpu(), sent_req=(sel * valid).sum(1).cpu())
            add(sid=b["rows"] * 0 + np.array(b["g"])[bi.cpu().numpy()], i=i.cpu(), j=j.cpu(),
                n=n[bi].cpu(), y=b["y"].cpu(), prob=torch.sigmoid(z).cpu(),
                sel_i=sel[bi, i].bool().cpu(), sel_j=sel[bi, j].bool().cpu())
            continue
        pred = model(W, b["P"], n).argmax(-1)
        sel = h_sel()
        add(sent_sid=b["g"], sent_n=n.cpu(), sent_req=(sel * valid).sum(1).cpu())
        bi, ti = valid.nonzero(as_tuple=True)
        gold, pr = b["Y"][bi, ti], pred[bi, ti]
        if model.task == "upos":  # tags, not head indices: no ROOT remapping
            add(sid=np.array(b["g"])[bi.cpu().numpy()], dep=ti.cpu(), n=n[bi].cpu(),
                gold=gold.cpu(), pred=pr.cpu(), word=W[bi, ti].cpu())
            continue
        add(sid=np.array(b["g"])[bi.cpu().numpy()], dep=ti.cpu(), n=n[bi].cpu(),
            gold=torch.where(gold == T, -1, gold).cpu(), pred=torch.where(pr == T, -1, pr).cpu(),
            sel=sel[bi, ti].bool().cpu())
    out = {k: np.concatenate(v) for k, v in out.items()}
    return out


def run(task, name, seed, epochs=80, lr=1e-3, bs=32, patience=10, out=OUT, cfg=None,
        save=False, treebank="en_ewt", model_cls=None, extra=None):
    """model_cls: a Parser subclass (bidir/p0.py); extra(model, d) -> dict added to the json."""
    path = out / ("" if treebank == "en_ewt" else treebank) / task / name / f"seed{seed}.npz"
    if path.exists():
        return str(path), "cached"
    c = cfg or configs()[name]
    lr = c.get("lr", lr)
    torch.manual_seed(seed), random.seed(seed), np.random.seed(seed)
    d = load(task, treebank)
    model = (model_cls or Parser)(d["n_words"], d["n_upos"], c, task).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng, best, t0 = random.Random(seed), (-1.0, None, -1), time.time()
    for ep in range(epochs):
        model.train()
        for b in batches(d, "train", task, bs, rng):
            loss = step(model, b)[0]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        calibrate(model, d)
        acc = evaluate(model, d, "dev")
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
        if ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    test = evaluate(model, d, "test")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **detail(model, d))
    if save:
        torch.save(model.state_dict(), path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(dict(
        task=task, treebank=treebank, name=name, cfg=c, seed=seed, test_acc=test, dev_acc=best[0],
        best_epoch=best[2], epochs_run=ep + 1, seconds=time.time() - t0,
        params=sum(p.numel() for p in model.parameters()),
        **(extra(model, d) if extra else {}))))
    return str(path), f"test {test:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["acc", "report"])
    ap.add_argument("--configs", nargs="*", help="default: all")
    ap.add_argument("--exp", nargs="*", type=int, help="only these experiments (1 2 3)")
    ap.add_argument("--tasks", nargs="+", default=["edge", "uas"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "report":
        from .channel_report import report
        return report()
    for task in a.tasks:  # build caches before forking
        load(task)
    C = configs()
    names = a.configs or [k for k, c in C.items() if not a.exp or c["exp"] in a.exp]
    jobs = sorted([(task, nm, s) for task in a.tasks for nm in names for s in a.seeds],
                  key=lambda j: (C[j[1]]["exp"], j[2]))  # main curves first
    # --threads: several runs share one process (and one copy of the data) when RAM is short;
    # the global RNG is then shared, so a seed fixes the data order but not bit-exact results
    pool = (ThreadPoolExecutor(a.threads) if a.threads > 1 else
            ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")))
    with pool as ex:
        futs = {ex.submit(run, *j, epochs=a.epochs): j for j in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)}] {futs[f]} -> {f.result()[1]}", flush=True)


if __name__ == "__main__":
    main()
