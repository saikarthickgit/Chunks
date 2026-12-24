"""bidir.channel: a chunk's word states read only their own chunk (plus what is sent)."""
import torch

from bidir.channel import Parser, configs


def feats(name, W, seed=0):
    torch.manual_seed(seed)
    m = Parser(500, 18, configs()[name]).eval()
    with torch.no_grad():
        return m.features(W, torch.ones_like(W), torch.tensor([W.size(1)]))


def test_block_no_message_reads_only_its_chunk():
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 4:] = torch.randint(2, 500, (8,))  # L=4: chunk 0 = words 0..3
    assert torch.equal(feats("L4o0_d0q1", W)[0, :4], feats("L4o0_d0q1", W2)[0, :4])
    assert not torch.equal(feats("full", W)[0, :4], feats("full", W2)[0, :4])


def test_shifted_grid():
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 2:] = torch.randint(2, 500, (10,))  # L=4, o=2: chunk 0 = words 0..1
    assert torch.equal(feats("L4o2_d0q1", W)[0, :2], feats("L4o2_d0q1", W2)[0, :2])


def test_message_is_only_crossing_channel():
    """Half split, 2-bit messages: Alice's states change exactly when Bob's bits change."""
    torch.manual_seed(1)
    m = Parser(500, 18, configs()["half0.5_d1q1"]).eval()
    m.msg.proj = torch.nn.Linear(256, 1)
    got = []
    m.msg.register_forward_hook(lambda mod, i, o: got.append(o[0, 1].clone()))
    W = torch.randint(2, 500, (1, 10))
    P, n = torch.ones_like(W), torch.tensor([10])
    with torch.no_grad():
        base = m.features(W, P, n)[0, :5]
        bits0 = got[-1]
        seen = set()
        for _ in range(40):
            W2 = W.clone()
            W2[0, 5:] = torch.randint(2, 500, (5,))
            f = m.features(W2, P, n)[0, :5]
            same_bits = torch.equal(got[-1], bits0)
            assert torch.equal(f, base) == same_bits
            seen.add(same_bits)
    assert seen == {True, False}


def test_reread_without_message_stays_local():
    torch.manual_seed(0)
    m = Parser(500, 18, dict(kind="block", L=4, o=0, d=0, q=1, reread=True)).eval()
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 4:] = torch.randint(2, 500, (8,))
    P, n = torch.ones_like(W), torch.tensor([12])
    with torch.no_grad():
        assert torch.equal(m.features(W, P, n)[0, :4], m.features(W2, P, n)[0, :4])


def test_rounds_depth_control_stays_local_and_messages_cross():
    """R = 4 passes: with no message the chunk sees only itself; with one, other chunks matter
    and every pass's features are kept."""
    from bidir.rounds import blk
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 4:] = torch.randint(2, 500, (8,))
    P, n = torch.ones_like(W), torch.tensor([12])
    for d, local in ((0, True), (32, False)):
        torch.manual_seed(0)
        m = Parser(500, 18, blk(4, d, 4)).eval()
        with torch.no_grad():
            a, b = m.features(W, P, n)[0, :4], m.features(W2, P, n)[0, :4]
        assert torch.equal(a, b) == local
        assert len(m._rounds) == 4


def test_transformer_chunks_stay_local_and_messages_cross():
    from bidir.rounds import blk
    W = torch.randint(2, 500, (1, 12))
    W2 = W.clone()
    W2[0, 4:] = torch.randint(2, 500, (8,))
    P, n = torch.ones_like(W), torch.tensor([12])
    for d, R, local in ((0, 1, True), (32, 4, False)):
        torch.manual_seed(0)
        m = Parser(500, 18, blk(4, d, R, enc="tf")).eval()
        with torch.no_grad():
            a, b = m.features(W, P, n)[0, :4], m.features(W2, P, n)[0, :4]
        assert torch.equal(a, b) == local
        assert len(m._rounds) == R


def _pt_batch(tok, words):
    e = tok(words, is_split_into_words=True)
    wid = [-1 if w is None else w for w in e.word_ids()]
    return dict(ids=torch.tensor([e.input_ids]), wid=torch.tensor([wid]),
                first=torch.tensor([[wid.index(w) for w in range(len(words))]]),
                n=torch.tensor([len(words)]))


def test_pretrained_only_the_quantized_messages_cross():
    """Other chunks changed (including their subword counts): a middle chunk's states do not move
    if the messages are frozen, and do move if they are not."""
    from bidir.channel import Quant
    from bidir.pretrained import PtParser
    from bidir.rounds import blk
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roberta-base", add_prefix_space=True)
    mid, long_ = "the old man walked".split(), ["antidisestablishmentarianism"] * 4
    a = "we saw it there".split() + mid + "and then we left".split()
    b = long_ + mid + long_
    for c, frozen, local in ((blk(4, 0, enc="pt"), False, True),
                             (blk(4, 32, 4, enc="pt"), True, True),
                             (blk(4, 128, 2, once=True, enc="pt"), True, True),
                             (blk(4, 32, 4, enc="pt"), False, False),
                             (blk(4, 128, 2, once=True, enc="pt"), False, False),
                             (dict(blk(4, 32, 4, enc="pt"), rx="mean"), False, False)):
        torch.manual_seed(0)
        m = PtParser(c, "roberta-base").eval()
        for lin in getattr(m, "inj", []):  # zero at init: give the residual path real weights
            torch.nn.init.normal_(lin.weight)
        for q in m.modules():
            if frozen and isinstance(q, Quant):
                q.register_forward_hook(lambda _, __, o: torch.zeros_like(o))
        with torch.no_grad():
            fa, fb = (m.features(_pt_batch(tok, w))[0, 4:8] for w in (a, b))
        same = torch.allclose(fa, fb, atol=1e-4)  # a different length moves floats by about 1e-5
        assert same == local
        if not local:  # the message reaches the word states themselves, not only the read
            assert not torch.allclose(fa[:, :768], fb[:, :768], atol=1e-4)


def test_bit_budget_is_128_sign_bits_per_chunk():
    """What crosses is measured at the Quant modules: every value is +-1, dims add up to 128."""
    from bidir.channel import Quant
    from bidir.pretrained import PtParser
    from bidir.rounds import blk
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roberta-base", add_prefix_space=True)
    W, P, n = torch.randint(2, 500, (1, 12)), torch.ones(1, 12, dtype=torch.long), torch.tensor([12])
    batch = _pt_batch(tok, "we saw it there and then we left the old man walked".split())
    for R, d, once in ((1, 128, False), (2, 64, False), (4, 32, False), (8, 16, False),
                       (2, 128, True), (4, 128, True)):
        models = [(Parser(500, 18, blk(4, d, R, once, enc=e)).eval(), (W, P, n)) for e in (None, "tf")]
        if R <= 4:
            models.append((PtParser(blk(4, d, R, once, enc="pt"), "roberta-base").eval(), (batch,)))
        for m, args in models:
            sent = []
            for q in m.modules():
                if isinstance(q, Quant):
                    q.register_forward_hook(lambda _, __, o: sent.append(o))
            with torch.no_grad():
                m.features(*args)
            assert sum(o.size(-1) for o in sent) == 128, (R, d, once, type(m))
            assert all(((o == 1) | (o == -1)).all() for o in sent)
