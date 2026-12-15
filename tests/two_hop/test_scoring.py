"""Scoring a whole answer as multiple choice."""

import numpy as np
import pandas as pd
import pytest


def test_summarise(lib):
    r = lib["summarise"]({"Cairo": np.log(0.2), "Paris": np.log(0.1), "Rome": np.log(0.1)}, "Cairo")
    assert r["right"] and r["rank"] == 1 and r["top_answer"] == "Cairo"
    assert r["share"] == pytest.approx(0.5)
    assert r["log_odds"] == pytest.approx(0.0)


def test_summarise_when_another_answer_wins(lib):
    r = lib["summarise"]({"Cairo": -3.0, "Paris": -1.0, "Rome": -2.0}, "Cairo")
    assert not r["right"] and r["rank"] == 3 and r["top_answer"] == "Paris" and r["log_odds"] < 0


def test_a_tie_for_first_is_not_right(lib):
    assert not lib["summarise"]({"Cairo": -1.0, "Paris": -1.0}, "Cairo")["right"]


def test_log_odds_stay_finite_when_certain(lib):
    r = lib["summarise"]({"Cairo": 0.0, "Paris": -80.0}, "Cairo")
    assert r["share"] == pytest.approx(1.0)
    assert r["log_odds"] == pytest.approx(80.0)


def test_shorter_spelling_absorbs_longer_one_of_the_same_answer(lib, stub_tok):
    assert lib["candidate_pieces"](stub_tok, {"A": ["ab", "abc"]})["A"] == [
        lib["pieces"](stub_tok, "ab")
    ]


def test_one_answer_cannot_start_another(lib, stub_tok):
    with pytest.raises(ValueError, match=r"A.*B|B.*A"):
        lib["candidate_pieces"](stub_tok, {"A": ["ab"], "B": ["abc"]})


def test_spellings_of_one_answer_are_added(lib):
    logs = np.log([0.1, 0.3, 0.2])
    assert lib["add_spellings"](logs, {"Cairo": [0, 1], "Paris": [2]}) == pytest.approx(
        {"Cairo": np.log(0.4), "Paris": np.log(0.2)}
    )


def test_two_answers_cannot_have_the_same_tokens(lib, stub_tok):
    with pytest.raises(ValueError, match=r"A.*B|B.*A"):
        lib["candidate_pieces"](stub_tok, {"A": ["ab"], "B": ["ab"]})


def test_winner_once_the_liking_is_removed(lib):
    """Lima is so unlikely without a clue that subtracting the liking makes it win."""
    table = pd.DataFrame(
        [
            ("base", "masri", i, capital, logp)
            for i, capital, logp in (
                ("no clue", "Cairo", -2.0),
                ("no clue", "Rome", -3.0),
                ("no clue", "Lima", -19.0),
                ("h01", "Cairo", -0.5),
                ("h01", "Rome", -4.0),
                ("h01", "Lima", -15.0),
            )
        ],
        columns=["model", "lang", "id", "capital", "logp"],
    )
    assert lib["corrected_winners"](table).loc[("base", "masri", "h01")] == "Lima"
    assert (
        lib["corrected_winners"](table, skip_least_liked=True).loc[("base", "masri", "h01")]
        == "Cairo"
    )
