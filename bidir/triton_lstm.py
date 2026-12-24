"""Fused LSTM recurrence in Triton: G readers with DIFFERENT weights run truly in parallel.

One program per (reader, batch tile of 16 rows) loops over all time steps itself; the recurrent
weights are re-read from L2 every step. Readers land on different
SMs, so the split's forward and backward halves (or fwd2's two forward chunks) advance at the
same time: critical path n/2 steps instead of n.
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sig(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _lstm_kernel(XW, W, OUT, HBUF, CBUF, LENS, B, BP, L, H: tl.constexpr, HC: tl.constexpr,
                 BB: tl.constexpr, PREC: tl.constexpr):
    """h and c live in small scratch buffers (G, BP, H) so hidden units can be done in chunks
    of HC (keeps each weight tile at H x HC); a CTA barrier separates the steps."""
    g = tl.program_id(0)
    rows = tl.program_id(1) * BB + tl.arange(0, BB)
    rmask = rows < B
    k = tl.arange(0, H)
    j = tl.arange(0, HC)
    lens = tl.load(LENS + g * B + rows, mask=rmask, other=0)
    hb = HBUF + g * BP * H + rows[:, None] * H
    cb = CBUF + g * BP * H + rows[:, None] * H
    wrow = W + g * H * 4 * H + k[:, None] * 4 * H  # W[g] is (H, 4H): h @ W
    xrow = XW + g * B * L * 4 * H + rows[:, None] * L * 4 * H
    orow = OUT + g * B * L * H + rows[:, None] * L * H
    for t in range(L):
        h = tl.load(hb + k[None, :])  # full previous h for the matmuls
        tl.debug_barrier()
        valid = (t < lens)[:, None] & rmask[:, None]
        x = xrow + t * 4 * H
        for c0 in tl.static_range(0, H, HC):
            u = c0 + j
            gi = tl.load(x + u[None, :], mask=rmask[:, None], other=0.0) + tl.dot(
                h, tl.load(wrow + u[None, :]), input_precision=PREC)
            gf = tl.load(x + H + u[None, :], mask=rmask[:, None], other=0.0) + tl.dot(
                h, tl.load(wrow + H + u[None, :]), input_precision=PREC)
            gg = tl.load(x + 2 * H + u[None, :], mask=rmask[:, None], other=0.0) + tl.dot(
                h, tl.load(wrow + 2 * H + u[None, :]), input_precision=PREC)
            go = tl.load(x + 3 * H + u[None, :], mask=rmask[:, None], other=0.0) + tl.dot(
                h, tl.load(wrow + 3 * H + u[None, :]), input_precision=PREC)
            c = tl.load(cb + u[None, :])
            c_new = _sig(gf) * c + _sig(gi) * (2.0 * _sig(2.0 * gg) - 1.0)
            h_new = _sig(go) * (2.0 * _sig(2.0 * c_new) - 1.0)
            tl.store(cb + u[None, :], c_new, mask=valid)
            tl.store(hb + u[None, :], h_new, mask=valid)
            tl.store(orow + t * H + u[None, :], h_new, mask=valid)
        tl.debug_barrier()


class TritonGroupedLSTM(nn.Module):
    """G single-layer LSTMs (PyTorch weights, gate order i, f, g, o) run in one kernel."""

    BB, HC = 16, 32

    def __init__(self, lstms, precision="ieee"):
        super().__init__()
        self.register_buffer("w_ih", torch.stack([m.weight_ih_l0.t() for m in lstms]).contiguous())
        self.register_buffer("w_hh", torch.stack([m.weight_hh_l0.t() for m in lstms]).contiguous())
        self.register_buffer("b", torch.stack([m.bias_ih_l0 + m.bias_hh_l0 for m in lstms]))
        self.H, self.prec = lstms[0].hidden_size, precision

    @torch.no_grad()
    def forward(self, x, lens=None):
        """x (G, B, L, E), each reader already in its own reading order; lens (G, B) or None.
        Returns (G, B, L, H) with zeros past each row's length."""
        G, B, L, _ = x.shape
        xw = (torch.matmul(x, self.w_ih.unsqueeze(1)) + self.b[:, None, None]).contiguous()
        if lens is None:
            lens = torch.full((G, B), L, dtype=torch.int32, device=x.device)
        out = x.new_zeros(G, B, L, self.H)
        BP = triton.cdiv(B, self.BB) * self.BB
        hbuf = x.new_zeros(G, BP, self.H)
        cbuf = x.new_zeros(G, BP, self.H)
        grid = (G, BP // self.BB)
        _lstm_kernel[grid](xw, self.w_hh, out, hbuf, cbuf, lens.int().contiguous(), B, BP, L,
                           H=self.H, HC=self.HC, BB=self.BB, PREC=self.prec, num_warps=4,
                           num_stages=1)
        return out


@triton.jit
def _lstm_persistent(XW, W, OUT, HBUF, CNT, LENS, B, BP, L, H: tl.constexpr,
                     HC: tl.constexpr, NCH: tl.constexpr, BB: tl.constexpr, PREC: tl.constexpr,
                     SPIN_LOAD: tl.constexpr):
    """Each reader is split over NCH programs that own HC hidden units each; a program keeps its
    weight slice in registers for the whole sentence. Programs of one reader exchange h through
    a double buffer and meet at an atomic-counter barrier after every step."""
    g = tl.program_id(0) // NCH
    ch = tl.program_id(0) % NCH
    tile = tl.program_id(1)
    rows = tile * BB + tl.arange(0, BB)
    rmask = rows < B
    k = tl.arange(0, H)
    u = ch * HC + tl.arange(0, HC)
    wrow = W + g * H * 4 * H + k[:, None] * 4 * H
    w_i = tl.load(wrow + u[None, :])
    w_f = tl.load(wrow + H + u[None, :])
    w_g = tl.load(wrow + 2 * H + u[None, :])
    w_o = tl.load(wrow + 3 * H + u[None, :])
    lens = tl.load(LENS + g * B + rows, mask=rmask, other=0)
    c = tl.zeros((BB, HC), tl.float32)
    xrow = XW + g * B * L * 4 * H + rows[:, None] * L * 4 * H + u[None, :]
    orow = OUT + g * B * L * H + rows[:, None] * L * H + u[None, :]
    hrow = HBUF + g * BP * H + rows[:, None] * H
    buf = 2 * (tl.num_programs(0) // NCH) * BP * H // 2  # size of one buffer = G * BP * H
    cnt = CNT + g * tl.num_programs(1) + tile
    for t in range(L):
        cur = hrow + (t % 2) * buf
        h = tl.load(cur + k[None, :], volatile=True)
        h_own = tl.load(cur + u[None, :], volatile=True)
        x = xrow + t * 4 * H
        gi = tl.load(x, mask=rmask[:, None], other=0.0) + tl.dot(h, w_i, input_precision=PREC)
        gf = tl.load(x + H, mask=rmask[:, None], other=0.0) + tl.dot(h, w_f, input_precision=PREC)
        gg = tl.load(x + 2 * H, mask=rmask[:, None], other=0.0) + tl.dot(
            h, w_g, input_precision=PREC)
        go = tl.load(x + 3 * H, mask=rmask[:, None], other=0.0) + tl.dot(
            h, w_o, input_precision=PREC)
        c_new = _sig(gf) * c + _sig(gi) * (2.0 * _sig(2.0 * gg) - 1.0)
        h_new = _sig(go) * (2.0 * _sig(2.0 * c_new) - 1.0)
        valid = (t < lens)[:, None] & rmask[:, None]
        c = tl.where(valid, c_new, c)
        tl.store(hrow + ((t + 1) % 2) * buf + u[None, :], tl.where(valid, h_new, h_own))
        tl.store(orow + t * H, h_new, mask=valid)
        tl.debug_barrier()
        tl.atomic_add(cnt, 1, sem="release")
        target = (t + 1) * NCH
        if SPIN_LOAD:  # poll with plain volatile loads, then one acquire to order what follows
            while tl.load(cnt, volatile=True) < target:
                pass
            tl.atomic_add(cnt, 0, sem="acquire")
        else:
            while tl.atomic_add(cnt, 0, sem="acquire") < target:
                pass
        tl.debug_barrier()


class TritonPersistentLSTM(TritonGroupedLSTM):
    """Same maths, but each reader spread over H/HC co-resident programs (weights in registers)."""

    HC, WARPS, SPIN_LOAD = 32, 4, False  # fastest on an RTX 4090 (see grouped.py sweep)

    @torch.no_grad()
    def forward(self, x, lens=None):
        G, B, L, _ = x.shape
        xw = (torch.matmul(x, self.w_ih.unsqueeze(1)) + self.b[:, None, None]).contiguous()
        if lens is None:
            lens = torch.full((G, B), L, dtype=torch.int32, device=x.device)
        out = x.new_zeros(G, B, L, self.H)
        BP = triton.cdiv(B, self.BB) * self.BB
        nch, tiles = self.H // self.HC, BP // self.BB
        assert G * nch * tiles <= torch.cuda.get_device_properties(x.device).multi_processor_count, \
            "all programs must be resident at once (spin barrier)"
        hbuf = x.new_zeros(2, G, BP, self.H)
        cnt = torch.zeros(G * tiles, dtype=torch.int32, device=x.device)
        _lstm_persistent[(G * nch, tiles)](xw, self.w_hh, out, hbuf, cnt, lens.int().contiguous(),
                                           B, BP, L, H=self.H, HC=self.HC, NCH=nch, BB=self.BB,
                                           PREC=self.prec, SPIN_LOAD=self.SPIN_LOAD,
                                           num_warps=self.WARPS, num_stages=1)
        return out
