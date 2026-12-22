"""nb05's measuring code, on made-up sentences and a tiny random model. No network, no GPU."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notebooks"))
import dialect_probe as dp


# ---- data ---------------------------------------------------------------------------------
def test_clean_decodes_html_and_keeps_arabic_letters_only():
    assert dp.clean("&amp;quot;ذَهَبَ&amp;quot; الولـد 12 ok!") == "ذهب الولد"


def aoc_rows():
    msa, egy = "['msa', 'msa', 'msa']", "['egyptian', 'egyptian', 'egyptian']"
    text = "كلمة اولى ثم ثانية ثم ثالثة"
    return pd.DataFrame(
        [
            (text, msa, 1, "youm7_c"),
            (text + " هنا", egy, 1, "youm7_c"),
            (text + " هناك", "['msa', 'msa', 'egyptian']", 2, "youm7_c"),  # not unanimous
            (text + " الان", msa, 3, "alghad_c"),  # another newspaper
            (text + "!", msa, 4, "youm7_c"),  # duplicate once cleaned
            ("قصير جدا", egy, 5, "youm7_c"),  # too short
        ],
        columns=["sentence", "dialect", "document", "source"],
    )


def test_youm7_keeps_unanimous_unique_long_enough_comments():
    df = dp.select_youm7(aoc_rows())
    assert df.y.tolist() == [0, 1]
    assert df.group.tolist() == [1, 1]


def test_dial2msa_uses_best_scored_version_of_each_tweet():
    raw = pd.DataFrame(
        {
            "egytomsa:confidence": [0.6, 1.0, 0.7],
            "id": [7, 7, 8],
            "msa": ["نص ضعيف", "نص جيد", "نص اخر"],
            "tweet": ["كلام كده", "كلام كده", "كلام تاني"],
        }
    )
    df = dp.select_dial2msa(raw)
    assert sorted(df[df.y == 0].text) == ["نص اخر", "نص جيد"]
    assert df.groupby("group").y.apply(sorted).tolist() == [[0, 1], [0, 1]]


def test_no_article_is_in_two_folds():
    groups = np.repeat(np.arange(40), 3)
    fold = dp.article_folds(groups, seed=0)
    assert set(fold) == set(range(5))
    assert all(len(set(fold[groups == g])) == 1 for g in range(40))


def toy_corpus(n=400, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    shared = [f"مشترك{c}" for c in "ابتثجحخد"]
    cues = (["هذا", "ليس", "سوف"], ["ده", "مش", "هيبقى"])
    rows = []
    for i in range(n):
        y = i % 2
        pool = cues[y if signal else rng.integers(2)]
        words = [str(rng.choice(pool if rng.random() < 0.5 else shared)) for _ in range(9)]
        rows.append((" ".join(words), y, i // 4))
    return pd.DataFrame(rows, columns=["text", "y", "group"])


def test_pairs_share_the_word_and_the_fold_and_differ_in_label():
    df = toy_corpus()
    w = dp.matched_windows(df, dp.article_folds(df.group.values, 0), len, cap=10, seed=0)
    for _, pair in w.groupby("pair"):
        assert sorted(pair.y) == [0, 1]
        assert pair.word.nunique() == 1 and pair.fold.nunique() == 1
        # len stands in for the tokenizer: contexts match in total number of pieces
        assert pair.context.str.replace(" ", "").str.len().nunique() == 1
    assert w.context.str.split().str.len().eq(3).all()


def test_each_word_is_capped_per_fold_and_the_draw_is_repeatable():
    df = toy_corpus()
    fold = dp.article_folds(df.group.values, 0)
    a, b = (dp.matched_windows(df, fold, len, cap=4, seed=3) for _ in range(2))
    assert a.groupby(["fold", "word"]).pair.nunique().max() == 4
    pd.testing.assert_frame_equal(a, b)


# ---- probes -------------------------------------------------------------------------------
def test_probe_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 20)) * rng.uniform(0.1, 9, 20)
    y = (x[:, 0] / x[:, 0].std() + rng.normal(size=600) > 0).astype(int)
    sk = StandardScaler().fit(x)
    for c in (0.001, 0.1):
        want = LogisticRegression(C=c, max_iter=5000, tol=1e-8).fit(sk.transform(x), y)
        got = dp.fit_probe(torch.tensor(x), torch.tensor(y), [c])[0]
        np.testing.assert_allclose(
            got(torch.tensor(x)).numpy(), want.decision_function(sk.transform(x)), atol=0.02
        )


def planted(signal, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    x = rng.normal(size=(n, 12)).astype(np.float32)
    x[:, 3] += signal * y
    return torch.tensor(x), y, (np.arange(n) // 2) % 5


def test_planted_signal_is_found_and_noise_is_chance():
    for signal, low, high in ((2.0, 0.88, 0.95), (0.0, 0.44, 0.56)):
        x, y, fold = planted(signal)
        r = dp.probe_layer(x, y, fold)
        assert low < dp.auc(y, r.scores) < high


def test_outer_test_fold_never_changes_what_was_chosen():
    x, y, fold = planted(1.0)
    before = dp.probe_layer(x, y, fold)
    y2 = y.copy()
    y2[fold == 0] = 1 - y2[fold == 0]
    after = dp.probe_layer(x, y2, fold)
    assert before.valid[0] == after.valid[0]
    np.testing.assert_array_equal(before.scores[fold == 0], after.scores[fold == 0])


def test_layer_is_chosen_per_fold_from_validation_scores():
    valid = np.array([[0.9, 0.1], [0.2, 0.8]])  # [layers, folds]
    scores = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    chosen, layers = dp.choose_layer(scores, valid, np.array([0, 1, 0]))
    assert chosen.tolist() == [1.0, 2.0, 1.0] and layers.tolist() == [0, 1]


def test_words_baseline_finds_cues_only_when_they_are_there():
    for signal, low, high in ((True, 0.8, 1.0), (False, 0.4, 0.6)):
        df = toy_corpus(600, signal=signal)
        w = dp.matched_windows(df, dp.article_folds(df.group.values, 0), len, cap=60, seed=0)
        r = dp.probe_words(w.context, w.y.values, w.fold.values, w.context[:20])
        assert low < dp.auc(w.y.values, r.scores) < high
        assert r.transfer.shape == (20,)


def test_flipping_labels_treats_each_article_as_one():
    group = np.repeat(np.arange(200), 4)
    y = np.tile([0, 1, 0, 1], 200)
    flipped = dp.flip_by_article(y, group, seed=0) != y
    assert all(len(set(flipped[group == g])) == 1 for g in range(200))
    assert 0.35 < flipped.mean() < 0.65


# ---- model states -------------------------------------------------------------------------
class ToyTokenizer:
    """One piece per letter, so words differ in length as they do in the real one."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 90 + 5 for c in text]


@pytest.fixture(scope="module")
def tiny():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=100, n_positions=64, n_embd=16, n_layer=3, n_head=2)
    return GPT2LMHeadModel(cfg).eval()


WINDOWS = pd.DataFrame(
    {
        "context": ["اب ت ثج", "ابج ح د", "ا ب ت", "رز سش صض"],
        "word": ["نص", "نص", "نصوص", "نصوص"],
    }
)


def test_layer_zero_is_identical_for_the_same_word(tiny):
    enc = dp.encode_windows(ToyTokenizer(), WINDOWS, max_len=32)
    states = dp.read_states(tiny, enc, batch=2)
    assert states.shape == (4, 4, 16)
    torch.testing.assert_close(states[0, 0], states[0, 1])
    assert not torch.allclose(states[1, 0], states[1, 1])


def test_states_match_the_model_run_without_padding(tiny):
    enc = dp.encode_windows(ToyTokenizer(), WINDOWS, max_len=32)
    states = dp.read_states(tiny, enc, batch=4).float()
    for i in range(4):
        ids = enc.ids[i][enc.mask[i]][None]
        pos = None  # the model's own numbering, from 0
        with torch.no_grad():
            out = tiny.transformer(ids, position_ids=pos, output_hidden_states=True)
        for layer in range(3):  # Hugging Face's last entry has the final LayerNorm applied
            torch.testing.assert_close(
                states[layer, i], out.hidden_states[layer][0, -1], atol=2e-3, rtol=2e-3
            )
        torch.testing.assert_close(
            tiny.transformer.ln_f(states[3, i]), out.hidden_states[3][0, -1], atol=5e-3, rtol=5e-3
        )


def test_long_windows_are_reported_not_cut():
    enc = dp.encode_windows(ToyTokenizer(), WINDOWS, max_len=12)
    assert enc.fits.tolist() == [True, True, True, False]  # lengths 11, 11, 11, 14


def test_word_vectors_average_the_context_pieces_only(tiny):
    enc = dp.encode_windows(ToyTokenizer(), WINDOWS, max_len=32)
    got = dp.word_vectors(tiny, enc)
    ids = ToyTokenizer().encode(" " + WINDOWS.context[0])
    torch.testing.assert_close(
        got[0].float(), tiny.transformer.wte.weight[ids].mean(0), atol=1e-3, rtol=1e-3
    )


def test_random_twin_has_the_same_shape_and_new_weights(tiny):
    a, b = (dp.random_twin(tiny.config, seed=s, device="cpu", dtype=torch.float32) for s in (1, 2))
    assert not torch.equal(a.transformer.wte.weight, tiny.transformer.wte.weight)
    assert not torch.equal(a.transformer.wte.weight, b.transformer.wte.weight)


# ---- verdicts -----------------------------------------------------------------------------
def test_gain_redraws_whole_groups():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 2000)
    good, bad = y + rng.normal(size=4000), rng.normal(size=4000)
    each = dp.gain([good], [bad], y, np.arange(4000), n_boot=300)
    grouped = dp.gain([good], [bad], y, np.repeat(np.arange(20), 200), n_boot=300)
    assert each.gain == pytest.approx(grouped.gain) and each.low > 0.2
    # 40 copies of 100 items hold 100 items' worth of evidence, not 4,000
    copies = [np.tile(v[:100], 40) for v in (good, bad, y)]
    few = dp.gain([copies[0]], [copies[1]], copies[2], np.tile(np.arange(100), 40), n_boot=300)
    assert few.high - few.low > 3 * (each.high - each.low)


@pytest.mark.parametrize(
    "low, high, checks, base, want",
    [
        (0.02, 0.06, {"x": 0.5}, 0.8, "yes"),
        (0.01, 0.03, {"x": 0.5}, 0.8, "yes, but too small to matter"),
        (-0.02, 0.03, {"x": 0.5}, 0.8, "no"),
        (-0.02, 0.09, {"x": 0.5}, 0.8, "can't tell"),
        (-0.09, -0.06, {"x": 0.5}, 0.8, "can't tell"),
        (0.02, 0.06, {"x": 0.6}, 0.8, "can't tell"),
        (0.02, 0.06, {"x": 0.5}, 0.91, "can't tell"),
    ],
)
def test_every_verdict_row(low, high, checks, base, want):
    g = dp.Gain(model=0.0, baseline=base, gain=(low + high) / 2, low=low, high=high)
    assert dp.verdict(g, checks) == want


# ---- the runner ---------------------------------------------------------------------------
def test_score_layers_end_to_end_and_reuses_only_matching_caches(tiny, tmp_path):
    df = toy_corpus(300)
    w = dp.matched_windows(df, dp.article_folds(df.group.values, 0), len, cap=20)
    enc = dp.encode_windows(ToyTokenizer(), w, max_len=40)
    few = dp.encode_windows(ToyTokenizer(), w[:10], max_len=40)
    loads = []

    def load():
        loads.append(1)
        return tiny

    def run(y):
        return dp.score_layers(
            "tiny", load, enc, y, w.fold.values, w.group.values, few, tmp_path, 1, "cpu"
        )

    y = w.y.values
    first = run(y)
    assert first.scores.shape == (4, len(w)) and first.transfer.shape == (4, 10)
    assert dp.auc(y, first.scores[0]) == pytest.approx(0.5, abs=0.01)  # the same word, so chance
    assert first.held_out(w.fold.values)[0].shape == (len(w),)
    assert dp.auc(y, first.vectors) > 0.8  # the cues are in the context
    np.testing.assert_array_equal(run(y).scores, first.scores)
    assert len(loads) == 1
    run(1 - y)
    assert len(loads) == 2


def test_cached_words_notices_changed_inputs(tmp_path, monkeypatch):
    df = toy_corpus(600)
    w = dp.matched_windows(df, dp.article_folds(df.group.values, 0), len, cap=60)
    y, fold, other = w.y.values, w.fold.values, w.context[:5]
    first = dp.cached_words("w", w.context, y, fold, other, tmp_path)
    np.testing.assert_array_equal(first.scores, dp.probe_words(w.context, y, fold, other).scores)
    calls, real = [], dp.probe_words
    monkeypatch.setattr(dp, "probe_words", lambda *a: calls.append(1) or real(*a))
    again = dp.cached_words("w", w.context, y, fold, other, tmp_path)
    np.testing.assert_array_equal(again.transfer, first.transfer)
    assert not calls
    dp.cached_words("w", w.context, 1 - y, fold, other, tmp_path)
    assert calls


# ---- the saved results --------------------------------------------------------------------
RESULTS = Path(__file__).resolve().parents[2] / "notebooks" / "results" / "nb05"


@pytest.mark.parametrize("name", ["verdicts.csv", "repeats.csv"])
def test_saved_verdicts_follow_from_the_saved_numbers(name):
    rows = pd.read_csv(RESULTS / name)
    assert len(rows)
    for r in rows.itertuples():
        assert dp.verdict(dp.Gain(r.model, r.baseline, r.gain, r.low, r.high), {}) == r.verdict


# ---- nb11: two pairs of varieties ---------------------------------------------------------
def test_select_tweets_strips_handles_merges_ya_and_balances():
    long = "كلمة في جملة طويلة هنا"
    raw = pd.DataFrame(
        [
            (f"@someone {long} على https://t.co/x #وسم", "EG"),
            (f"{long} علي", "EG"),  # the same tweet once cleaned and merged
            (f"{long} مصرى", "EG"),
            (f"{long} شو", "LB"),
            (f"{long} هيدا", "LB"),
            (f"{long} هيك", "LB"),
            (f"{long} غادي", "MA"),
            ("قصير جدا", "LB"),
        ],
        columns=["text", "dialect"],
    )
    df = dp.select_tweets(raw, ("LB", "EG"), per_side=2, seed=0)
    assert df.y.value_counts().to_dict() == {0: 2, 1: 2}
    assert sorted(df[df.y == 1].text) == sorted([f"{long} علي", f"{long} مصري"])
    assert df.group.is_unique


@pytest.mark.parametrize(
    "word, place",
    [
        ("مصر", 1),
        ("وبمصر", 1),
        ("المصريين", 1),
        ("للبنان", 1),
        ("بيروت", 1),
        ("لبن", 0),
        ("مصير", 0),
    ],
)
def test_places_are_recognised_with_their_prefixes(word, place):
    assert dp.is_place(word) == bool(place)


def test_a_place_on_one_side_drops_the_whole_pair():
    w = pd.DataFrame(
        {
            "context": ["في مصر", "في بيت", "يا ناس", "يا عم"],
            "word": ["كل"] * 4,
            "pair": [0, 0, 1, 1],
        }
    )
    assert dp.without_places(w).pair.tolist() == [1, 1]


def test_draw_pairs_keeps_whole_pairs_and_refuses_too_few():
    w = pd.DataFrame({"pair": np.repeat(np.arange(50), 2), "y": [0, 1] * 50})
    drawn = dp.draw_pairs(w, 20, seed=1)
    assert len(drawn) == 40 and drawn.groupby("pair").y.sum().eq(1).all()
    with pytest.raises(ValueError):
        dp.draw_pairs(w, 51, seed=1)


def test_gain_difference_is_centred_and_wider_than_either_gain():
    rng = np.random.default_rng(0)
    y, group = np.tile([0, 1], 1500), np.arange(3000)
    strong, weak, noise = (k * y + rng.normal(size=3000) for k in (1.5, 0.5, 0))
    a, b = ([strong], [noise], y, group), ([weak], [noise], y, group)
    d = dp.gain_difference(a, b, n_boot=300)
    ga, gb = dp.gain(*a, n_boot=300), dp.gain(*b, n_boot=300)
    assert d.gain == pytest.approx(ga.gain - gb.gain)
    assert d.low < d.gain < d.high
    assert d.high - d.low > max(ga.high - ga.low, gb.high - gb.low)


@pytest.mark.parametrize(
    "low, high, ok, want",
    [
        (0.02, 0.06, True, "they differ"),
        (-0.08, -0.01, True, "they differ"),
        (0.01, 0.03, True, "they differ, but too little to matter"),
        (-0.03, -0.01, True, "they differ, but too little to matter"),
        (-0.02, 0.03, True, "no meaningful difference"),
        (-0.02, 0.07, True, "can't tell"),
        (0.02, 0.06, False, "can't tell"),
    ],
)
def test_every_difference_verdict(low, high, ok, want):
    assert dp.difference_verdict(dp.Gain(0, 0, (low + high) / 2, low, high), ok) == want


def test_scores_without_a_second_dataset(tiny, tmp_path):
    df = toy_corpus(300)
    w = dp.matched_windows(df, dp.article_folds(df.group.values, 0), len, cap=20)
    enc = dp.encode_windows(ToyTokenizer(), w, max_len=40)
    args = (w.y.values, w.fold.values)
    r = dp.score_layers("t", lambda: tiny, enc, *args, w.group.values, None, tmp_path, 0, "cpu")
    assert r.scores.shape == (4, len(w)) and r.transfer.size == 0
    words = dp.cached_words("w", w.context, *args, None, tmp_path)
    again = dp.cached_words("w", w.context, *args, None, tmp_path)
    np.testing.assert_array_equal(words.scores, again.scores)


def test_saved_nb11_verdicts_follow_from_the_saved_numbers():
    rows = pd.read_csv(RESULTS.parent / "nb11" / "verdicts.csv")
    assert rows.question.nunique() == 3 and len(rows) == 9
    for r in rows.itertuples():
        g = dp.Gain(r.model, r.baseline, r.gain, r.low, r.high)
        differs = r.question.startswith("3.")
        assert (dp.difference_verdict(g, True) if differs else dp.verdict(g, {})) == r.verdict
