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


# ---- word controls --------------------------------------------------------- #
def repeated_words(n_words=60, repeats=10):
    """One-hot words that each occur several times: easy to remember, nothing to learn."""
    labels = np.random.default_rng(1).permutation(np.arange(n_words) % 2)
    return np.eye(n_words), labels, np.repeat(np.arange(n_words), repeats)


def test_sample_words_maps_occurrences_to_words():
    sentences = ["كتاب جديد و كتاب", "بيت جديد"] * 10
    words, occ = probes.sample_words(sentences, n=30, seed=0)
    assert sorted(words) == sorted({"كتاب", "جديد", "بيت"})  # one-letter words are dropped
    assert len(occ) == 30 and set(occ) == set(range(len(words)))
    again = probes.sample_words(sentences, n=30, seed=0)
    assert words == again[0] and np.array_equal(occ, again[1])
    assert len(probes.sample_words(sentences, n=10_000)[1]) == 50  # no more than there are


def test_coin_flip_labels_are_fair_and_seeded():
    a = probes.coin_flip_labels(5_000, seed=0)
    assert set(a) == {0, 1} and 0.47 < a.mean() < 0.53
    assert np.array_equal(a, probes.coin_flip_labels(5_000, seed=0))
    assert not np.array_equal(a, probes.coin_flip_labels(5_000, seed=1))


def test_heldout_folds_share_no_word():
    x, y, occ = repeated_words()
    assert probes.split_auc(x, y, occ, seed=0, by="occurrence") > 0.8
    scores = [probes.heldout_auc(x, y, seed=s) for s in range(5)]
    assert abs(np.mean(scores) - 0.5) < 0.1


def test_word_split_holds_words_out():
    x, y, occ = repeated_words()
    scores = [probes.split_auc(x, y, occ, seed=s, by="word") for s in range(10)]
    assert abs(np.mean(scores) - 0.5) < 0.1


def test_too_few_examples_raises():
    y = np.zeros(50, dtype=int)
    y[:3] = 1
    with pytest.raises(ValueError, match="only 3"):
        probes.heldout_auc(np.random.default_rng(0).normal(size=(50, 4)), y, seed=0)


# ---- source and frequency -------------------------------------------------- #
def test_source_counts():
    counts = probes.source_counts([[1, 1, 2], [2, 3]], np.array([0, 1]), vocab_size=5)
    assert counts.tolist() == [[0, 2, 1, 0, 0], [0, 0, 1, 1, 0]]


def test_tweet_leaning_uses_rates_not_counts():
    # Piece 0: 20 of 1,000 in Wikipedia, 10 of 100 in tweets. Rarer in count, commoner in rate.
    counts = np.array([[20, 980], [10, 90]])
    assert probes.tweet_leaning(counts).tolist() == [1, 0]
    assert probes.tweet_leaning(np.array([[5, 5], [5, 5]])).tolist() == [0, 0]


def test_arabic_only():
    id_to_str = {0: "[UNK]", 1: "كتاب", 2: "abc", 3: "١٢", 4: "كتاب!", 5: "ال"}
    assert probes.arabic_only(id_to_str, 6).tolist() == [False, True, False, False, False, True]


@pytest.mark.parametrize("share_with_one_count", [0.0, 0.8])
def test_balance_equalises_every_group(share_with_one_count):
    rng = np.random.default_rng(0)
    totals = rng.integers(20, 5_000, 1_000)
    totals[: int(1_000 * share_with_one_count)] = 20
    y = (rng.random(1_000) < 0.3).astype(int)
    keep = probes.balance_by_frequency(y, totals, seed=0)
    assert len(keep) == len(set(keep)) and len(keep) >= 300
    groups = probes.frequency_groups(totals)
    for g in np.unique(groups[keep]):
        inside = y[keep][groups[keep] == g]
        assert inside.sum() * 2 == len(inside)


def test_balance_removes_frequency():
    rng = np.random.default_rng(0)
    totals = np.exp(rng.uniform(3, 9, 3_000)).astype(int)
    log_count = np.log(totals)[:, None]
    y = (rng.random(3_000) < 1 / (1 + np.exp(-(log_count[:, 0] - 6) * 1.2))).astype(int)
    assert probes.heldout_auc(log_count, y, seed=0) > 0.8
    keep = probes.balance_by_frequency(y, totals, seed=0)
    assert 0.40 < probes.heldout_auc(log_count[keep], y[keep], seed=0) < 0.60


# ---- gains and verdicts ---------------------------------------------------- #
def test_planted_signal_is_learned():
    rng = np.random.default_rng(0)
    y = np.arange(600) % 2
    pairs = []
    for _ in range(5):
        start = rng.normal(size=(600, 8))
        trained = start.copy()
        trained[:, 0] += y
        pairs.append((trained, start))
    gain = probes.paired_gain(pairs, y, n_boot=500)
    assert gain.low <= gain.gain <= gain.high and len(gain.per_seed) == 5
    assert gain.gain == pytest.approx(gain.trained - gain.untrained)
    assert probes.verdict(gain, {}) == "learned"


def test_two_untrained_tables_are_not_learned():
    rng = np.random.default_rng(0)
    y = probes.coin_flip_labels(1_500, seed=0)
    pairs = [(rng.normal(size=(1_500, 16)), rng.normal(size=(1_500, 16))) for _ in range(10)]
    chosen = [np.sort(rng.choice(1_500, 1_200, replace=False)) for _ in range(10)]
    gain = probes.paired_gain(pairs, y, chosen=chosen, n_boot=500)
    assert not probes.verdict(gain, {}).startswith("learned")
    assert 0.45 < gain.untrained < 0.55


def test_gain_point_estimate_matches_heldout_auc():
    rng = np.random.default_rng(0)
    y = np.arange(200) % 2
    trained, start = rng.normal(size=(200, 4)) + y[:, None], rng.normal(size=(200, 4))
    gain = probes.paired_gain([(trained, start)], y, n_boot=50)
    # The pair's own position sets its folds, so the first pair uses seed 0.
    assert gain.trained == pytest.approx(probes.heldout_auc(trained, y, seed=0))
    assert gain.untrained == pytest.approx(probes.heldout_auc(start, y, seed=0))


@pytest.mark.parametrize(
    ("low", "high", "checks", "expected"),
    [
        (0.01, 0.06, {}, "learned"),
        (0.01, 0.05, {}, "learned"),
        (0.01, 0.04, {}, "learned, but too small to matter"),
        (0.0, 0.04, {}, "not learned"),
        (-0.04, 0.04, {}, "not learned"),
        (-0.05, 0.04, {}, "can't tell"),
        (-0.01, 0.05, {}, "can't tell"),
        (-0.20, -0.10, {}, "can't tell"),
        (0.01, 0.06, {"coin flip": 0.56}, "can't tell"),
        (0.01, 0.06, {"coin flip": 0.44}, "can't tell"),
        (0.01, 0.06, {"coin flip": float("nan")}, "can't tell"),
        (0.01, 0.06, {"a": 0.45, "b": 0.55}, "learned"),
    ],
)
def test_verdict_rules(low, high, checks, expected):
    gain = probes.Gain(0.6, 0.6, (low + high) / 2, low, high, [])
    assert probes.verdict(gain, checks) == expected


# ---- synthetic corpus ------------------------------------------------------ #
def test_synthetic_corpus_supports_every_step():
    corpus = probes.synthetic_control_corpus()
    sentences, register = corpus["sentences"], corpus["register"]
    assert len(sentences) == len(register) == 800 and register.sum() == 400
    encode, vocab_size = probes.whitespace_encoder(sentences)
    counts = probes.source_counts([encode(s) for s in sentences], register, vocab_size)
    words = sorted({w for s in sentences for w in s.split()})
    assert len(words) >= 300
    assert probes.arabic_only(dict(enumerate(words)), len(words)).all()
    assert 0.15 < probes.definite_labels(words).mean() < 0.60
    totals = counts.sum(axis=0)[1:]
    assert totals.max() >= 20 * np.median(totals)
    usable = np.where(totals >= 3)[0]
    y = probes.tweet_leaning(counts)[1:][usable]
    assert len(probes.balance_by_frequency(y, totals[usable], seed=0, n_groups=5)) >= 40
    assert probes.synthetic_control_corpus()["sentences"] == sentences


def test_small_synthetic_corpus_is_unchanged():
    import hashlib

    text = "\n".join(probes.synthetic_dialect_corpus()["sentences"])
    assert hashlib.sha256(text.encode()).hexdigest()[:12] == "413b9b7ab789"


def test_buckwalter():
    assert probes.buckwalter("الكتاب") == "AlktAb"
    assert probes.buckwalter("شغّال أوي") == "$g~Al >wy"
    assert probes.buckwalter("ok ٣") == "ok ٣"


# ---- caches notice changed settings ---------------------------------------- #
@pytest.mark.parametrize("change", [{"lr": 0.1}, {"batch_size": 2}, {"seq_len": 10}])
def test_cache_notices_changed_settings(tmp_path, change):
    path = str(tmp_path / "model.pt")
    probes.train_zero_layer(small_cfg(), IDS, cache_path=path)
    cached = probes.train_zero_layer(small_cfg(**change), IDS, cache_path=path)
    fresh = probes.train_zero_layer(small_cfg(**change), IDS)
    assert torch.equal(cached["model"].w_e, fresh["model"].w_e)


def test_cache_notices_a_different_corpus(tmp_path):
    path = str(tmp_path / "model.pt")
    probes.train_zero_layer(small_cfg(), IDS, cache_path=path)
    cached = probes.train_zero_layer(small_cfg(), IDS[::-1], cache_path=path)
    fresh = probes.train_zero_layer(small_cfg(), IDS[::-1])
    assert torch.equal(cached["model"].w_e, fresh["model"].w_e)


def test_unreadable_cache_is_retrained(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"half a file")
    result = probes.train_zero_layer(small_cfg(), IDS, cache_path=str(path))
    assert len(result["losses"]) == 5
    assert probes.train_zero_layer(small_cfg(), IDS, cache_path=str(path))["w_e_init"] is not None


def fake_streams(monkeypatch):
    import datasets

    def load_dataset(name, *_args, **_kwargs):
        if "wikipedia" in name:
            return [{"text": f"جملة طويلة من ويكيبيديا رقم {i}"} for i in range(50)]
        return [{"dialect": "EG", "text": f"تغريدة مصرية رقم {i}"} for i in range(50)]

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)


def test_corpus_cache_notices_changed_sizes(tmp_path, monkeypatch):
    fake_streams(monkeypatch)
    path = str(tmp_path / "corpus.json")
    assert len(probes.load_dialect_corpus(6, 4, cache_path=path)["sentences"]) == 10
    assert (
        probes.load_dialect_corpus(12, 5, cache_path=path)["register"].tolist()
        == [0] * 12 + [1] * 5
    )


def test_corpus_cache_is_reused(tmp_path, monkeypatch):
    fake_streams(monkeypatch)
    path = tmp_path / "corpus.json"
    first = probes.load_dialect_corpus(6, 4, cache_path=str(path))
    monkeypatch.setattr("datasets.load_dataset", None)  # any download would now fail
    assert probes.load_dialect_corpus(6, 4, cache_path=str(path))["sentences"] == first["sentences"]


def test_training_says_which_model_it_is_on(capsys):
    probes.train_table_pairs(small_cfg(), IDS, [0, 1])
    printed = capsys.readouterr().out
    assert "training model 1 of 2" in printed and "training model 2 of 2" in printed


# ---- matched folds and interval width --------------------------------------- #
def matched_sample():
    rng = np.random.default_rng(0)
    totals = np.exp(rng.uniform(3, 9, 1_200)).astype(int)
    y = (rng.random(1_200) < 0.3).astype(int)
    keep = probes.balance_by_frequency(y, totals, seed=0)
    return totals, y, keep, probes.frequency_pairs(y, totals, keep)


def test_frequency_pairs_join_one_of_each_label_in_a_group():
    totals, y, keep, pair_ids = matched_sample()
    groups = probes.frequency_groups(totals)
    for p in np.unique(pair_ids):
        pieces = keep[pair_ids == p]
        assert sorted(y[pieces]) == [0, 1] and len(set(groups[pieces])) == 1


def test_matched_folds_put_balanced_frequency_at_chance():
    # Ordinary folds sit below 0.5 here: holding out one label tips its group the other way.
    totals, y, keep, pair_ids = matched_sample()
    group_number = np.eye(20)[probes.frequency_groups(totals)[keep]]
    plain = [probes.heldout_auc(group_number, y[keep], seed=s) for s in range(5)]
    matched = [
        probes.heldout_auc(group_number, y[keep], seed=s, pair_ids=pair_ids) for s in range(5)
    ]
    assert np.mean(plain) < 0.47
    assert np.mean(matched) == pytest.approx(0.5, abs=0.01)


def test_paired_gain_uses_matched_folds():
    totals, y, keep, pair_ids = matched_sample()
    x = np.eye(20)[probes.frequency_groups(totals)]
    gain = probes.paired_gain([(x, x)], y, chosen=[keep], pair_ids=[pair_ids], n_boot=20)
    assert gain.trained == pytest.approx(
        probes.heldout_auc(x[keep], y[keep], seed=0, pair_ids=pair_ids)
    )


def test_interval_widens_with_fewer_items():
    def width(n):
        rng = np.random.default_rng(0)
        y = np.arange(n) % 2
        pair = (rng.normal(size=(n, 4)), rng.normal(size=(n, 4)))
        gain = probes.paired_gain([pair], y, n_boot=400)  # one pair: only items are redrawn
        return gain.high - gain.low

    assert width(100) > 2 * width(1_600) > 0


def test_folds_on_different_scales_are_comparable(monkeypatch):
    # Each fold's probe gets its own offset; ranking within folds must cancel it.
    offsets = iter([0, 100, -300, 50, 900])
    monkeypatch.setattr(probes, "_fit_and_score", lambda _x, _y, test: test[:, 0] + next(offsets))
    y = np.arange(200) % 2
    x = (y + np.random.default_rng(0).random(200) * 0.5)[:, None]
    assert probes.heldout_auc(x, y, seed=0) > 0.99


def test_bigger_corpus_cache_is_cut_down_not_replaced(tmp_path, monkeypatch):
    fake_streams(monkeypatch)
    path = tmp_path / "corpus.json"
    small = probes.load_dialect_corpus(6, 4)
    probes.load_dialect_corpus(12, 5, cache_path=str(path))
    before = path.read_bytes()
    monkeypatch.setattr("datasets.load_dataset", None)  # any download would now fail
    cut = probes.load_dialect_corpus(6, 4, cache_path=str(path))
    assert cut["sentences"] == small["sentences"]
    assert cut["register"].tolist() == small["register"].tolist()
    assert path.read_bytes() == before
