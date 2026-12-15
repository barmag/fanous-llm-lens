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


@pytest.mark.parametrize("name,rows", [
    ("answers", 1620), ("spelling_coverage", 360), ("leads", 7722), ("layer_tops", 17640), ("rounded", 3240),
])
def test_nothing_is_missing(name, rows):
    table = pd.read_csv(RESULTS / f"{name}.csv")
    assert len(table) == rows
    assert not table.drop(columns=["right_no_fame"], errors="ignore").isna().any().any()
