"""The committed verdicts must follow from the committed scores. Needs no GPU and no model."""

import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "notebooks" / "results" / "nb10"
FACTS = REPO / "eval" / "prompts" / "two-hop-facts-v1.json"


def test_saved_verdicts_follow_from_the_saved_scores(lib):
    saved = pd.read_csv(RESULTS / "verdicts.csv", float_precision="round_trip")
    again = lib["all_verdicts"](lib["load_tables"](RESULTS))
    assert len(saved) == 14
    pd.testing.assert_frame_equal(again, saved, check_exact=False, rtol=0, atol=1e-9)


def test_results_belong_to_the_current_facts_and_code(lib):
    info = json.loads((RESULTS / "run_info.json").read_text(encoding="utf-8"))
    assert info["facts_checksum"] == lib["facts_checksum"](FACTS)
    assert info["scoring_version"] == lib["SCORING_VERSION"]
    assert info["models"] == {m["name"]: m["revision"] for m in lib["MODELS"].values()}


@pytest.mark.parametrize(
    "name,rows",
    [
        ("answers", 1620),
        ("spelling_coverage", 360),
        ("leads", 7722),
        ("layer_tops", 17640),
        ("rounded", 3240),
        ("capital_scores", 14760),
        ("volvo_search", 40),
    ],
)
def test_nothing_is_missing(name, rows):
    table = pd.read_csv(RESULTS / f"{name}.csv")
    assert len(table) == rows
    assert not table.drop(columns=["right_no_fame"], errors="ignore").isna().any().any()


def test_capital_scores_agree_with_the_answers(lib):
    scores = pd.read_csv(RESULTS / "capital_scores.csv", float_precision="round_trip")
    answers = pd.read_csv(RESULTS / "answers.csv", float_precision="round_trip")
    answers = answers[(answers.question == "two_hop") & (answers.second_hop == "capital")]
    answers = answers.set_index(["model", "lang", "id"]).sort_index()
    top = (
        scores.loc[scores.groupby(["model", "lang", "id"]).logp.idxmax()]
        .set_index(["model", "lang", "id"])
        .capital
    )
    assert (top.loc[answers.index] == answers.top_answer).all()
    right = {
        f["id"]: f["answers"]["en"][0]
        for f in json.loads(FACTS.read_text(encoding="utf-8"))["facts"]
    }
    winners = lib["corrected_winners"](scores).loc[answers.index]
    expected = winners == [right[i] for _, _, i in answers.index]
    assert (expected == (answers.right_no_fame == 1)).all()
