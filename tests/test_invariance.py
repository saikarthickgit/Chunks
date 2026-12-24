"""Directionality checks: every state reads exactly the tokens its design says it reads."""
import torch

from bidir.encoders import DESIGNS, Encoder


def make(name):
    torch.manual_seed(0)
    return Encoder(500, 18, **DESIGNS[name]).eval()


def encode(enc, w):
    p = torch.ones_like(w)
    with torch.no_grad():
        return enc(w, p, torch.tensor([w.size(1)]))


def test_full_prefix_suffix():
    enc, n, k = make("full"), 20, 8
    w = torch.randint(2, 500, (1, n))
    w2 = w.clone()
    w2[0, k + 1:] = torch.randint(2, 500, (n - k - 1,))
    H1, _ = encode(enc, w)
    H2, _ = encode(enc, w2)
    assert torch.equal(H1[0, :k + 1, :128], H2[0, :k + 1, :128])  # F_1..k untouched
    w3 = w.clone()
    w3[0, :k] = torch.randint(2, 500, (k,))
    H3, _ = encode(enc, w3)
    assert torch.equal(H1[0, k:, 128:], H3[0, k:, 128:])  # B_k..n untouched


def test_split_blind_pair_and_seam():
    n, i, j = 20, 3, 15  # cut at s=10: i reads F (0..3), j reads B (15..19)
    w = torch.randint(2, 500, (1, n))
    w2 = w.clone()
    w2[0, i + 1:j] = torch.randint(2, 500, (j - i - 1,))
    H1, _ = encode(make("split_none_p0.5"), w)
    H2, _ = encode(make("split_none_p0.5"), w2)
    assert torch.equal(H1[0, i], H2[0, i]) and torch.equal(H1[0, j], H2[0, j])
    _, N1 = encode(make("split_seam_p0.5"), w)
    _, N2 = encode(make("split_seam_p0.5"), w2)
    assert not torch.allclose(N1, N2)  # the seam note has read the span


def test_overlap_shares_word():
    n, s = 20, 10
    enc = make("split_overlap_p0.5")
    w = torch.randint(2, 500, (1, n))
    w2 = w.clone()
    w2[0, s] = (w[0, s] + 1) % 498 + 2
    _, N1 = encode(enc, w)
    _, N2 = encode(enc, w2)
    assert not torch.allclose(N1[0, :128], N2[0, :128])  # forward half read word s
    assert not torch.allclose(N1[0, 128:], N2[0, 128:])  # backward half read word s


def test_padding_does_not_leak():
    for name in ("full", "split_seam_p0.5", "fwd2_seam_p0.5", "split_overlap_p0.25",
                 "split_shared_seam_p0.5"):
        enc = make(name)
        a, b = torch.randint(2, 500, (1, 9)), torch.randint(2, 500, (1, 23))
        Ha, Na = encode(enc, a)
        W = torch.zeros(2, 23, dtype=torch.long)
        W[0, :9], W[1] = a[0], b[0]
        with torch.no_grad():
            H, N = enc(W, torch.ones_like(W), torch.tensor([9, 23]))
        assert torch.allclose(Ha[0], H[0, :9], atol=1e-6)
        if Na is not None:
            assert torch.allclose(Na[0], N[0], atol=1e-6)


def test_shared_split_blind_pair():
    n, i, j = 20, 3, 15
    w = torch.randint(2, 500, (1, n))
    w2 = w.clone()
    w2[0, i + 1:j] = torch.randint(2, 500, (j - i - 1,))
    H1, N1 = encode(make("split_shared_seam_p0.5"), w)
    H2, N2 = encode(make("split_shared_seam_p0.5"), w2)
    assert torch.equal(H1[0, i], H2[0, i]) and torch.equal(H1[0, j], H2[0, j])
    assert not torch.allclose(N1, N2)


def test_fused_kernel_matches_cudnn():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    torch.backends.cudnn.allow_tf32 = True  # the fused kernel runs in TF32 like cuDNN's default
    for name in ("full", "fwd", "bwd", "split_seam_p0.5", "split_overlap_p0.5", "fwd2_seam_p0.5",
                 "chunks_fwd_k1", "chunks_meet_k4", "chunks_fwd_k8", "chunks_bi_k2",
                 "chunks_bi_k4", "split_seam_p0.5_win2"):
        enc = make(name).cuda()
        W = torch.randint(2, 500, (5, 31), device="cuda")
        W[1, 9:] = 0
        W[3, 2:] = 0
        n = torch.tensor([31, 9, 31, 2, 17], device="cuda")
        with torch.no_grad():
            H1, N1 = enc(W, torch.ones_like(W), n)
            enc.fused = True
            H2, N2 = enc(W, torch.ones_like(W), n)
        assert (H1 - H2).abs().max() < 5e-3, name
        if N1 is not None:
            assert (N1 - N2).abs().max() < 5e-3, name


def test_chunks_read_only_their_chunk():
    n = 24  # K=4 chunks of 6: [0,6) fwd, [6,12) bwd, [12,18) fwd, [18,24) bwd
    enc = make("chunks_meet_k4")
    w = torch.randint(2, 500, (1, n))
    H1, N1 = encode(enc, w)
    w2 = w.clone()
    w2[0, 13] = (w[0, 13] + 1) % 498 + 2  # inside chunk 3 (forward, starts at 12)
    H2, N2 = encode(enc, w2)
    changed = (H1[0] - H2[0]).abs().amax(-1) > 0
    assert changed.nonzero().flatten().tolist() == list(range(13, 18))
    assert (N1[0, :256] == N2[0, :256]).all() and (N1[0, 384:] == N2[0, 384:]).all()
    assert not torch.equal(N1[0, 256:384], N2[0, 256:384])


def test_chunks_k1_is_forward_plus_last_state():
    torch.manual_seed(0)
    a = Encoder(500, 18, **DESIGNS["chunks_fwd_k1"]).eval()
    torch.manual_seed(0)
    b = Encoder(500, 18, **DESIGNS["fwd"]).eval()
    b.f.load_state_dict(a.readers[0].state_dict())
    b.wemb.load_state_dict(a.wemb.state_dict()), b.pemb.load_state_dict(a.pemb.state_dict())
    w = torch.randint(2, 500, (1, 15))
    Ha, Na = encode(a, w)
    Hb, _ = encode(b, w)
    assert torch.allclose(Ha, Hb) and torch.allclose(Na[0], Hb[0, -1])


def test_short_sentence_with_many_chunks():
    enc = make("chunks_meet_k8")
    W = torch.randint(2, 500, (3, 10))
    with torch.no_grad():
        H, N = enc(W, torch.ones_like(W), torch.tensor([3, 10, 1]))
    assert torch.isfinite(H).all() and N.shape == (3, 8 * 128)


def test_window_sees_only_two_neighbours():
    enc = make("chunks_fwd_k1_win2")  # forward reader: word 5 never reads words 6+ ...
    w = torch.randint(2, 500, (1, 20))
    H1, _ = encode(enc, w)
    for k, expect_change in [(6, True), (7, True), (8, False)]:
        w2 = w.clone()
        w2[0, k] = (w[0, k] + 1) % 498 + 2
        H2, _ = encode(enc, w2)
        assert (not torch.equal(H1[0, 5], H2[0, 5])) == expect_change  # ... except via window


def test_bi_chunks_read_both_directions_within_chunk_only():
    enc = make("chunks_bi_k2")  # chunks [0,10) and [10,20)
    w = torch.randint(2, 500, (1, 20))
    H1, _ = encode(enc, w)
    w2 = w.clone()
    w2[0, 8] = (w[0, 8] + 1) % 498 + 2
    H2, _ = encode(enc, w2)
    changed = ((H1[0] - H2[0]).abs().amax(-1) > 0).nonzero().flatten().tolist()
    assert changed == list(range(10))  # whole first chunk (both directions), nothing after
