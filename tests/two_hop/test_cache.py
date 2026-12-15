"""Scores are saved piece by piece, so an interrupted run resumes and a changed input starts fresh."""

import pandas as pd


def counted(value):
    """A stand-in for an expensive scoring run, and a list that grows each time it is called."""
    calls = []

    def make():
        calls.append(1)
        return pd.DataFrame({"x": [value]})

    return make, calls


def test_second_call_does_not_rescore(lib, tmp_path):
    make, calls = counted(0.1 + 0.2)  # a number that a careless CSV round trip would change
    a = lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum="aaa")
    b = lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum="aaa")
    assert len(calls) == 1
    assert a.equals(b) and b["x"][0] == 0.1 + 0.2


def test_changed_facts_are_rescored(lib, tmp_path):
    make, calls = counted(1)
    for checksum in ("aaa", "bbb"):
        lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum=checksum)
    assert len(calls) == 2


def test_models_and_pieces_do_not_mix(lib):
    path = lib["cache_path"]
    names = {
        path(s, m, p, out_dir="x", checksum="aaa").name
        for s in ("answers", "rounded")
        for m in ("base", "earth")
        for p in ("a", "b")
    }
    assert len(names) == 8


def test_interrupted_write_is_ignored(lib, tmp_path):
    path = lib["cache_path"]("answers", "gemma", "all", out_dir=tmp_path, checksum="aaa")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text("x\n1")  # a half-written leftover
    make, calls = counted(2)
    got = lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum="aaa")
    assert got["x"].tolist() == [2] and len(calls) == 1


def test_model_is_loaded_only_when_something_is_missing(lib, monkeypatch):
    loads, frees = [], []
    monkeypatch.setitem(lib, "load_model", lambda key: loads.append(key) or ("tok", "model"))
    monkeypatch.setitem(lib, "free_model", frees.append)
    with lib["Loader"]("gemma") as get:
        pass
    assert loads == [] and frees == []
    with lib["Loader"]("gemma") as get:
        assert get() == get() == ("tok", "model")
    assert loads == ["gemma"] and frees == ["model"]
