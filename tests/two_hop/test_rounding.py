"""Simulated 8-bit and 4-bit weights."""

import pytest
import torch


def some_weights(rows=8, columns=256):
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(0))


def test_levels_and_error_order(lib):
    w = some_weights()
    err = {
        h: (lib["round_weights"](w, h) - w).pow(2).mean().item() for h in ("int8", "int4", "nf4")
    }
    assert err["int8"] < err["nf4"] < err["int4"]
    for how in ("int4", "nf4"):
        assert len(lib["round_weights"](w, how)[0, :64].unique()) <= 16


def test_largest_weight_of_each_group_is_kept(lib):
    w = some_weights(1, 64)
    top = w.abs().argmax()
    for how in ("int8", "int4", "nf4"):
        assert lib["round_weights"](w, how)[0, top].item() == pytest.approx(
            w[0, top].item(), rel=1e-6
        )


def test_shift_moves_the_groups(lib):
    w, r = some_weights(4, 128), lib["round_weights"]
    assert not torch.equal(r(w, "int4"), r(w, "int4", shift=16))
    assert torch.equal(r(w, "int4", shift=16), r(w.roll(-16, -1), "int4").roll(16, -1))


def test_unknown_method_is_refused(lib):
    with pytest.raises(ValueError, match="int5"):
        lib["round_weights"](some_weights(), "int5")


def test_weights_come_back_even_after_an_error(lib):
    model = torch.nn.ModuleDict({"a": torch.nn.Linear(64, 4), "lm_head": torch.nn.Linear(64, 4)})
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(RuntimeError), lib["rounded"](model, "int4", 0):
        assert not torch.equal(model["a"].weight, before["a.weight"])
        assert torch.equal(model["lm_head"].weight, before["lm_head.weight"])
        raise RuntimeError
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
