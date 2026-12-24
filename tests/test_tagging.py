"""Tagging control (bidir/tagging.py): gold tags are the target and never the input."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_upos_input_hidden_and_targets_are_tags():
    from bidir.channel import batches, load
    d = load("upos")
    b = next(batches(d, "dev", "upos", 64))
    assert int(b["P"].abs().sum()) == 0
    for k, i in enumerate(b["g"]):
        w, p, _ = d["dev"][i]
        assert b["Y"][k, :len(p)].tolist() == p
        assert (b["Y"][k, len(p):] == -100).all()


def test_tagging_plan_matches_rounds_grid():
    from bidir.tagging import plan
    P = plan()
    assert len(P) == 1 + 2 * (2 + 3 * 3)
    assert "L2o0_d32q1_R4" in P and "L4o0_d128q1_R4once" in P and "L2o0_d0q1_R8" in P
