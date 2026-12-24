"""Strictly directional encoders and the split / seam / overlap designs.

Every LSTM is single-layer and runs over one contiguous segment of the sentence, so a state is
exactly a function of the tokens its segment has read so far (checked in tests/test_invariance.py).

Designs (n = sentence length, s = clamp(round(p*n), 1, n-1)):
  full        F over 1..n and B over n..1, fused per token [F_t; B_t]
  full_small  same with a smaller hidden size (default 90 ~ the LSTM FLOPs of one 128 pass)
  fwd / bwd   one direction over the whole sentence
  split       F over [0,s), B over [s,n); token t gets F_t if t<s else B_t       (half-way reading)
  fwd2        two separate forward LSTMs over [0,s) and [s,n)                      (two forward chunks)
  chunks      K separate LSTMs over K equal chunks [floor(c*n/K), floor((c+1)*n/K)); mode "fwd"
              reads every chunk forward, mode "meet" alternates forward / backward so neighbouring
              readers meet at every other cut. Note = every chunk's end state (K x hidden).
              K=1 fwd = forward LSTM + its last state; K=2 meet ~ split+seam; K=2 fwd ~ fwd2+seam.
              mode "bi" runs a forward AND a backward reader inside every chunk (2K readers):
              each word sees both directions within its chunk; note = [fwd end; bwd end] per chunk.
Local window (window=w > 0, any design): z_i = ReLU(W [h_i; e_{i-w}; ...; e_{i+w}]) with the
word(+UPOS) embeddings e of the w neighbours on each side (zeros outside the sentence).
Notes (one vector per sentence, appended to every pair / classifier input):
  none        no note
  seam        the two states at the cut: [F_{s-1}; B_s] (fwd2: [F1_{s-1}; F2_{n-1}])
  overlap     F also reads word s, so both chunks share it: note [F_s; B_s]
  ctrl        same size, taken outside any pair: [F_0; B_{n-1}] (each has read one word)
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def run_segment(lstm, x, start, end, reverse):
    """Run `lstm` over x[b, start[b]:end[b]], reversed where `reverse` (a bool, or a (B,) bool
    tensor so one call can mix directions).

    Returns states placed back at their token positions (B, T, H; zeros elsewhere) and the
    final state of each segment (B, H)."""
    B, T, _ = x.shape
    L = (end - start).clamp(min=1)
    k = torch.arange(int(L.max()), device=x.device).unsqueeze(0)
    valid = k < L.unsqueeze(1)
    rev = torch.as_tensor(reverse, device=x.device).expand(B).unsqueeze(1)
    idx = torch.where(rev, end.unsqueeze(1) - 1 - k, start.unsqueeze(1) + k)
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    seg = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))
    packed = pack_padded_sequence(seg, L.cpu(), batch_first=True, enforce_sorted=False)
    out, _ = pad_packed_sequence(lstm(packed)[0], batch_first=True, total_length=seg.size(1))
    H = out.size(-1)
    full = out.new_zeros(B, T + 1, H)
    dest = torch.where(valid, idx, torch.full_like(idx, T))
    full.scatter_(1, dest.unsqueeze(-1).expand(-1, -1, H), out)
    last = out.gather(1, (L - 1).view(B, 1, 1).expand(-1, 1, H)).squeeze(1)
    return full[:, :T], last


def run_fused(kern, x, segs):
    """GPU inference path: run several readers (start, end, reverse) at the same time with the
    fused Triton kernel `kern` (one reader per segment, same order as its LSTMs).
    Returns each reader's states placed back at their token positions (list of (B, T, H))."""
    B, T, E = x.shape
    Ls = [(e - s).clamp(min=1) for s, e, _ in segs]
    Lmax = int(torch.stack(Ls).max())  # one sync for all readers
    k = torch.arange(Lmax, device=x.device).unsqueeze(0)
    idxs, valids = [], []
    for (s, e, rev), L in zip(segs, Ls):
        valid = k < L.unsqueeze(1)
        idx = (e.unsqueeze(1) - 1 - k) if rev else (s.unsqueeze(1) + k)
        idxs.append(torch.where(valid, idx, torch.zeros_like(idx)))
        valids.append(valid)
    xs = torch.stack([x.gather(1, i.unsqueeze(-1).expand(-1, -1, E)) for i in idxs])
    out = kern(xs, torch.stack(Ls))  # (G, B, Lmax, H), zeros past each length
    res = []
    for o, idx, valid in zip(out, idxs, valids):
        full = o.new_zeros(B, T + 1, o.size(-1))
        dest = torch.where(valid, idx, torch.full_like(idx, T))
        full.scatter_(1, dest.unsqueeze(-1).expand(-1, -1, o.size(-1)), o)
        res.append(full[:, :T])
    return res


def at(states, pos):
    """states (B,T,H), pos (B,) -> (B,H)."""
    return states.gather(1, pos.view(-1, 1, 1).expand(-1, 1, states.size(-1))).squeeze(1)


class Encoder(nn.Module):
    def __init__(self, n_words, n_upos, design="full", note="none", p=0.5, hidden=128,
                 wdim=100, pdim=32, shared=False, K=2, mode="meet", window=0):
        super().__init__()
        self.design, self.note, self.p, self.shared = design, note, p, shared
        self.fused = False  # True: GPU inference runs all readers at once (bidir/triton_lstm.py)
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=0)
        self.pemb = nn.Embedding(max(n_upos, 1), pdim, padding_idx=0) if pdim else None
        d_in = wdim + (pdim or 0)
        mk = lambda: nn.LSTM(d_in, hidden, batch_first=True)
        if design in ("full", "full_small"):
            self.f, self.b = mk(), mk()
            self.dim = 2 * hidden
        elif design in ("fwd", "split", "fwd2"):
            self.f = mk()
            if design == "split" and shared:  # one LSTM for both halves, told the direction
                self.dir = nn.Parameter(torch.zeros(2, d_in))
            elif design == "split":
                self.b = mk()
            if design == "fwd2":
                self.f2 = mk()
            self.dim = hidden
        elif design == "bwd":
            self.b = mk()
            self.dim = hidden
        elif design == "chunks":
            self.K, self.mode = K, mode
            per = 2 if mode == "bi" else 1
            self.readers = nn.ModuleList(mk() for _ in range(per * K))
            self.dim = per * hidden
        else:
            raise ValueError(design)
        if note != "none" and design not in ("split", "fwd2", "chunks"):
            raise ValueError("notes only apply to split designs")
        if design == "fwd2" and note not in ("none", "seam"):
            raise ValueError("fwd2 supports note none|seam")
        n_ends = (K * (2 if mode == "bi" else 1)) if design == "chunks" else 2
        self.note_dim = 0 if note == "none" else n_ends * hidden
        self.window = window
        if window:
            self.win = nn.Sequential(nn.Linear(self.dim + (2 * window + 1) * d_in, self.dim),
                                     nn.ReLU())

    def _run(self, x, readers):
        """readers: [(lstm, start, end, reverse)] -> their states at token positions.
        Independent readers run at the same time when `fused` (GPU, inference only)."""
        if self.fused and x.is_cuda and not self.training:
            lstms = [r[0] for r in readers]
            key = tuple((id(m), *(q._version for q in m.parameters())) for m in lstms)
            if getattr(self, "_kern_key", None) != key:  # rebuild after any weight update
                from .triton_lstm import TritonPersistentLSTM
                self._kern = TritonPersistentLSTM(lstms, "tf32").to(x.device)
                self._kern_key = key
            return run_fused(self._kern, x, [r[1:] for r in readers])
        return [run_segment(m, x, a, b, r)[0] for m, a, b, r in readers]

    def cut(self, n):
        return (n.float() * self.p).round().long().clamp(min=1).minimum(n - 1).clamp(min=1)

    def embed(self, words, upos):
        x = self.wemb(words)
        return torch.cat([x, self.pemb(upos)], -1) if self.pemb is not None else x

    def forward(self, words, upos, n):
        """words/upos (B,T), n (B,) lengths -> token reps (B,T,dim), note (B,note_dim) or None."""
        x = self.embed(words, upos)
        H, note = self._core(x, n)
        if self.window:
            w, T = self.window, x.size(1)
            inside = (torch.arange(T, device=x.device)[None] < n[:, None]).unsqueeze(-1)
            xp = Fn.pad(x * inside, (0, 0, w, w))  # zeros outside the sentence
            H = self.win(torch.cat([H] + [xp[:, k:k + T] for k in range(2 * w + 1)], -1))
        return H, note

    def _core(self, x, n):
        zero = torch.zeros_like(n)
        d = self.design
        if d in ("full", "full_small"):
            F, Bk = self._run(x, [(self.f, zero, n, False), (self.b, zero, n, True)])
            return torch.cat([F, Bk], -1), None
        if d == "fwd":
            return self._run(x, [(self.f, zero, n, False)])[0], None
        if d == "bwd":
            return self._run(x, [(self.b, zero, n, True)])[0], None
        if d == "chunks":
            return self._chunks(x, n)
        s = self.cut(n)
        tok = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        first = (tok < s.unsqueeze(1)).unsqueeze(-1)
        if d == "fwd2":
            F1, F2 = self._run(x, [(self.f, zero, s, False), (self.f2, s, n, False)])
            H = torch.where(first, F1, F2)
            note = torch.cat([at(F1, s - 1), at(F2, n - 1)], -1) if self.note == "seam" else None
            return H, note
        f_end = s + 1 if self.note == "overlap" else s
        if self.shared:  # both halves in ONE call: critical path n/2 instead of n
            B = x.size(0)
            x2 = torch.cat([x + self.dir[0], x + self.dir[1]], 0)
            rev = torch.arange(2 * B, device=x.device) >= B
            out, _ = run_segment(self.f, x2, torch.cat([zero, s]), torch.cat([f_end, n]), rev)
            F, Bk = out[:B], out[B:]
        else:
            F, Bk = self._run(x, [(self.f, zero, f_end, False), (self.b, s, n, True)])
        H = torch.where(first, F, Bk)
        note = {
            "none": None,
            "seam": lambda: torch.cat([at(F, s - 1), at(Bk, s)], -1),
            "overlap": lambda: torch.cat([at(F, s), at(Bk, s)], -1),
            "ctrl": lambda: torch.cat([at(F, zero), at(Bk, n - 1)], -1),
        }[self.note]
        return H, (note() if note else None)


def _chunk_forward(self, x, n):
    K = self.K
    bounds = n.unsqueeze(1) * torch.arange(K + 1, device=x.device) // K  # (B, K+1)
    bi = self.mode == "bi"
    readers, ends = [], []
    for c in range(K):
        a, e = bounds[:, c], bounds[:, c + 1]
        empty = e <= a  # sentence shorter than K: give the reader one dummy word, zero its note
        a = torch.where(empty, (n - 1).clamp(min=0), a)
        e = torch.where(empty, a + 1, e)
        if bi:  # forward and backward reader inside the chunk
            readers += [(self.readers[2 * c], a, e, False), (self.readers[2 * c + 1], a, e, True)]
            ends += [(e - 1, empty), (a, empty)]
            continue
        rev = self.mode == "meet" and c % 2 == 1
        readers.append((self.readers[c], a, e, rev))
        ends.append((a if rev else e - 1, empty))
    S = torch.stack(self._run(x, readers))  # (K or 2K, B, T, H)
    tok = torch.arange(x.size(1), device=x.device)
    cid = (tok[None, None, :] >= bounds[:, 1:K, None]).sum(1)  # chunk of every token (B, T)
    pick = lambda St: St.gather(0, cid[None, :, :, None].expand(1, -1, -1, St.size(-1)))[0]
    H = torch.cat([pick(S[0::2]), pick(S[1::2])], -1) if bi else pick(S)
    if self.note == "none":
        return H, None
    note = torch.cat([torch.where(empty[:, None], 0.0, at(S[c], pos))
                      for c, (pos, empty) in enumerate(ends)], -1)
    return H, note


Encoder._chunks = _chunk_forward


def cmp(a, b):
    return torch.cat([a, b, a * b, (a - b).abs()], -1)


class Head(nn.Module):
    """Paper's MLP head: Linear->256, ReLU, dropout 0.2, Linear."""

    def __init__(self, d_in, n_out, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


class PairModel(nn.Module):
    """Edge existence: score cmp(h_i, h_j) [+ note] for ordered pairs."""

    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.head = Head(4 * enc.dim + enc.note_dim, 1)

    def pair_logits(self, H, note, b, i, j):
        r = cmp(H[b, i], H[b, j])
        if note is not None:
            r = torch.cat([r, note[b]], -1)
        return self.head(r).squeeze(-1)

    def forward(self, words, upos, n, b, i, j):
        H, note = self.enc(words, upos, n)
        return self.pair_logits(H, note, b, i, j)


DESIGNS = {  # name -> Encoder kwargs
    "full": dict(design="full"),
    "full_small": dict(design="full_small", hidden=90),
    "fwd": dict(design="fwd"),
    "bwd": dict(design="bwd"),
}
for _p in (0.1, 0.25, 0.5, 0.75, 0.9):
    for _note in ("none", "seam", "overlap", "ctrl"):
        DESIGNS[f"split_{_note}_p{_p}"] = dict(design="split", note=_note, p=_p)
    for _note in ("none", "seam"):
        DESIGNS[f"fwd2_{_note}_p{_p}"] = dict(design="fwd2", note=_note, p=_p)
DESIGNS["split_shared_seam_p0.5"] = dict(design="split", note="seam", p=0.5, shared=True)
for _K in (1, 2, 4, 8):
    for _mode in ("fwd", "meet"):
        if not (_K == 1 and _mode == "meet"):
            DESIGNS[f"chunks_{_mode}_k{_K}"] = dict(design="chunks", note="seam", K=_K, mode=_mode)
for _K in (2, 4):
    DESIGNS[f"chunks_bi_k{_K}"] = dict(design="chunks", note="seam", K=_K, mode="bi")
for _base in ("split_seam_p0.5", "chunks_fwd_k1", "chunks_meet_k2", "full"):
    DESIGNS[f"{_base}_win2"] = dict(DESIGNS[_base], window=2)
