"""Fast CPU tests for the probing-ladder helper (notebooks/education/probes.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# probes.py lives beside the notebooks, not in the installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notebooks" / "education"))
import probes

IDS = np.random.default_rng(0).integers(1, 30, 400).tolist()


def small_cfg(**changes):
    settings = {
        "vocab_size": 30,
        "d_model": 8,
        "seq_len": 8,
        "batch_size": 4,
        "max_steps": 5,
        "device": "cpu",
    }
    return probes.ZeroLayerConfig(**(settings | changes))


def write_old_cache(path, cfg):
    """A cache file as probe_a wrote it: no seed, steps or starting table."""
    result = probes.train_zero_layer(cfg, IDS)
    torch.save(
        {
            "state_dict": result["model"].state_dict(),
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "losses": result["losses"],
            "final_loss": result["final_loss"],
        },
        path,
    )
    return result


# ---- training, caching and memory ----------------------------------------- #
def test_initial_table_is_the_real_start():
    result = probes.train_zero_layer(small_cfg(seed=3), IDS)
    torch.manual_seed(3)
    fresh = probes.ZeroLayerModel(30, 8, max_len=8).w_e
    assert torch.equal(result["w_e_init"], fresh)
    assert not torch.equal(result["w_e_init"], result["model"].w_e)


def test_cache_matches_seed_and_steps(tmp_path):
    path = str(tmp_path / "model.pt")
    first = probes.train_zero_layer(small_cfg(), IDS, cache_path=path)
    again = probes.train_zero_layer(small_cfg(), IDS, cache_path=path)
    assert torch.equal(first["model"].w_e, again["model"].w_e)
    assert torch.equal(first["w_e_init"], again["w_e_init"])
    other_seed = probes.train_zero_layer(small_cfg(seed=1), IDS, cache_path=path)
    assert not torch.equal(first["model"].w_e, other_seed["model"].w_e)
    longer = probes.train_zero_layer(small_cfg(seed=1, max_steps=7), IDS, cache_path=path)
    assert len(longer["losses"]) == 7


def test_old_cache_loads(tmp_path):
    path = tmp_path / "model.pt"
    old = write_old_cache(path, small_cfg())
    before = path.read_bytes()
    loaded = probes.train_zero_layer(small_cfg(), IDS, cache_path=str(path))
    assert torch.equal(loaded["model"].w_e, old["model"].w_e)
    assert loaded["w_e_init"] is None
    assert path.read_bytes() == before


def test_old_cache_is_retrained_for_pairs(tmp_path):
    write_old_cache(tmp_path / "seed0.pt", small_cfg())
    (pair,) = probes.train_table_pairs(small_cfg(), IDS, [0], cache_dir=str(tmp_path))
    torch.manual_seed(0)
    assert np.array_equal(pair.untrained, probes.ZeroLayerModel(30, 8, max_len=8).w_e.numpy())
    assert not np.array_equal(pair.trained, pair.untrained)


def test_pairs_follow_their_seeds(tmp_path):
    fresh = probes.train_table_pairs(small_cfg(), IDS, [0, 1], cache_dir=str(tmp_path))
    cached = probes.train_table_pairs(small_cfg(), IDS, [0, 1], cache_dir=str(tmp_path))
    assert [p.seed for p in fresh] == [0, 1]
    assert not np.array_equal(fresh[0].untrained, fresh[1].untrained)
    for a, b in zip(fresh, cached, strict=True):
        assert np.array_equal(a.trained, b.trained) and np.array_equal(a.untrained, b.untrained)


def test_failed_save_leaves_no_cache(tmp_path, monkeypatch):
    def broken_save(_obj, target):
        Path(target).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken_save)
    path = tmp_path / "model.pt"
    with pytest.raises(OSError, match="disk full"):
        probes.train_zero_layer(small_cfg(), IDS, cache_path=str(path))
    assert not path.exists()


def test_low_memory_stops_and_keeps_finished_models(tmp_path, monkeypatch):
    readings = iter([50.0, 50.0, 3.0])
    monkeypatch.setattr(probes, "available_ram_gb", lambda: next(readings))
    with pytest.raises(RuntimeError) as err:
        probes.train_table_pairs(small_cfg(), IDS, [0, 1, 2], cache_dir=str(tmp_path))
    for words in ("3.0 GB", "8", "free"):
        assert words in str(err.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["seed0.pt", "seed1.pt"]


def test_unknown_memory_is_allowed(monkeypatch):
    monkeypatch.setattr(probes, "available_ram_gb", lambda: None)
    probes.check_memory(min_gpu_gb=0.0)
