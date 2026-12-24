"""bidir.p0: the budget-limited decoder sees other chunks only through the messages."""
import torch

from bidir.p0 import P0Parser, blk, bit_entropy


def scores(c, W, freeze=False, seed=0):
    torch.manual_seed(seed)
    m = P0Parser(500, 18, c).eval()
    for mod in m.modules():  # all scorer weights are zero-init: randomise them
        for p in mod.parameters(recurse=False):
            torch.nn.init.normal_(p, std=0.1)
    if freeze:  # every message is a constant: nothing about other chunks arrives
        from bidir.channel import Quant
        for mod in m.modules():
            if isinstance(mod, Quant):
                mod.forward = lambda h, d=mod.proj.out_features: torch.ones(*h.shape[:-1], d)
    with torch.no_grad():
        return m(W, torch.ones_like(W), torch.tensor([W.size(1)]))


def test_budget_limited_rows_see_other_chunks_only_through_messages():
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 4:] = torch.randint(2, 500, (8,))  # L = 4: dependents 0..3 keep their chunk
    for c in (blk(4, 0, bl=1), blk(4, 0, 4, bl=1)):
        assert torch.equal(scores(c, W)[0, :4], scores(c, W2)[0, :4])
    for c in (blk(4, 32, 4, bl=1), blk(4, 128, 4, once=True, bl=1), blk(4, 128, bl=1)):
        assert torch.equal(scores(c, W, True)[0, :4], scores(c, W2, True)[0, :4])
        assert not torch.equal(scores(c, W)[0, :4], scores(c, W2)[0, :4])


def test_standard_decoder_is_not_budget_limited():
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 4:] = torch.randint(2, 500, (8,))
    c = blk(4, 0)
    assert not torch.equal(scores(c, W)[0, :4], scores(c, W2)[0, :4])


def test_shuffled_messages_come_from_another_sentence():
    torch.manual_seed(0)
    m = P0Parser(500, 18, blk(4, 32, 4, shuf=1)).eval()
    W = torch.randint(2, 500, (6, 12))  # batch > R = 4, so nothing returns to its sentence
    P, n = torch.ones_like(W), torch.full((6,), 12)
    with torch.no_grad():
        a = m.features(W, P, n)[0]
        W2 = W.clone()
        W2[0, 4:] = torch.randint(2, 500, (8,))  # change sentence 0 outside chunk 0
        b = m.features(W2, P, n)[0]
        W3 = W.clone()
        W3[5, 4:] = torch.randint(2, 500, (8,))  # change the sentence it receives from
        c = m.features(W3, P, n)[0]
    assert torch.equal(a[:4], b[:4])  # own sentence's other chunks do not reach chunk 0
    assert not torch.equal(a[:4], c[:4])  # the neighbour's do


def test_bit_entropy():
    import numpy as np
    rng = np.random.default_rng(0)
    hb, hp, n = bit_entropy(np.where(rng.random((4096, 8)) < 0.5, 1.0, -1.0))
    assert abs(hb - 8) < 0.05 and 7.8 < hp <= 8
    hb, hp, _ = bit_entropy(np.ones((100, 8)))
    assert hb == 0 and hp == 0


def test_shuffle_refuses_small_batches():
    import pytest
    m = P0Parser(500, 18, blk(4, 32, 4, shuf=1)).eval()
    W = torch.randint(2, 500, (2, 12))
    with pytest.raises(AssertionError):
        m.features(W, torch.ones_like(W), torch.tensor([12, 12]))


def test_chow_liu_sees_copied_bits():
    import numpy as np
    from bidir.p0 import chow_liu
    rng = np.random.default_rng(0)
    b = np.where(rng.random((8192, 4)) < 0.5, 1.0, -1.0)
    assert abs(chow_liu(b) - 4) < 0.05
    assert abs(chow_liu(np.concatenate([b, b], 1)) - 4) < 0.05  # 8 bits, 4 of them copies
