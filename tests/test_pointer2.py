"""Pointer chasing v2: task, predicted threshold, and that only message bits cross the cut."""
import pytest
import torch

pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from bidir.pointer2 import KMAX, LOGN, N, Pointer2, plan, protocol_ok, sample


def test_answer_follows_alternating_functions():
    gen = torch.Generator(device="cuda").manual_seed(0)
    fA, fB, v0, k, y = sample(64, [1, 2, 3, 4], gen)
    for i in range(64):
        v = int(v0[i])
        for j in range(1, int(k[i]) + 1):
            v = int((fA if j % 2 else fB)[i, v])
        assert v == int(y[i])


def test_protocol_threshold_is_R_ge_k():
    for k in range(2, KMAX + 1):
        assert protocol_ok(k, LOGN, k) and not protocol_ok(k - 1, LOGN, k)
        assert not protocol_ok(8, LOGN - 1, k)  # a pointer does not fit in one exchange
    assert protocol_ok(1, 0, 1)
    # "once" can never send a whole table in this grid
    assert max(c["R"] * c["b"] for c in plan().values() if c.get("once")) < N * LOGN


def _outputs(c, fB):
    torch.manual_seed(0)
    m = Pointer2(c).cuda().eval()
    gen = torch.Generator(device="cuda").manual_seed(1)
    fA, _, v0, k, _ = sample(32, [1, 2, 3, 4], gen)
    with torch.no_grad():
        return m(fA, fB, v0, k), m


def test_no_leak_without_bits_and_full_model_sees_B():
    gen = torch.Generator(device="cuda").manual_seed(2)
    fB1, fB2 = sample(32, [1], gen)[1], sample(32, [1], gen)[1]
    for c in (dict(kind="chunk", R=4, b=0), dict(kind="chunk", R=1, b=0)):
        assert torch.equal(_outputs(c, fB1)[0], _outputs(c, fB2)[0])
    # with messages, and in the full model, B's input changes A's output
    for c in (dict(kind="chunk", R=4, b=LOGN), dict(kind="full", depth=2)):
        assert not torch.allclose(_outputs(c, fB1)[0], _outputs(c, fB2)[0])


def test_message_budget():
    gen = torch.Generator(device="cuda").manual_seed(3)
    fB = sample(32, [1], gen)[1]
    for c, n_msgs, bits in ((dict(kind="chunk", R=4, b=5), 8, 5),
                            (dict(kind="chunk", R=4, b=5, once=True), 2, 20)):
        _, m = _outputs(c, fB)
        assert len(m.sent) == n_msgs  # two chunks per exchange
        for x in m.sent:
            assert x.shape[-1] == bits and set(x.unique().tolist()) <= {-1.0, 1.0}


def test_examples_do_not_mix():
    """Each example's output depends only on its own f_B (a broadcast bug once mixed a batch)."""
    gen = torch.Generator(device="cuda").manual_seed(4)
    fB = sample(32, [1], gen)[1]
    fB2 = fB.clone()
    fB2[1:] = sample(31, [1], gen)[1]  # change every example except the first
    for c in (dict(kind="chunk", R=4, b=5), dict(kind="chunk", R=2, b=8, once=True)):
        assert torch.allclose(_outputs(c, fB)[0][0], _outputs(c, fB2)[0][0], atol=1e-5)


def test_fix_variants():
    from bidir.pointer2 import LAYERS, chain, plan_fix
    gen = torch.Generator(device="cuda").manual_seed(5)
    fA, fB, v0, k, y = sample(16, [4], gen)
    assert torch.equal(chain(fA, fB, v0, 4)[-1], y)
    for nm, c in plan_fix().items():
        m = Pointer2(c).cuda()
        if c.get("tie"):
            assert len(m.layers) == LAYERS // c["R"]
        out = m(fA, fB, v0, k)
        assert out.shape == (16, N)
        assert len(m.aux_logits) == (c["R"] if c.get("aux") else 0)
