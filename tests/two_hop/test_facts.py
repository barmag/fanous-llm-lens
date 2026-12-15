"""The two facts files: the real list, and the small one used while building notebook 10."""

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "eval" / "prompts" / "two-hop-facts-v1.json"
DEV = Path(__file__).with_name("dev-facts.json")


@pytest.mark.parametrize("path,n_capital,n_language", [(REAL, 40, 20), (DEV, 7, 2)])
def test_counts_and_unique_answers(path, n_capital, n_language):
    facts = json.loads(path.read_text(encoding="utf-8"))["facts"]
    kinds = [f["second_hop"] for f in facts]
    assert (kinds.count("capital"), kinds.count("language")) == (n_capital, n_language)
    assert len({f["answers"]["en"][0] for f in facts}) == len(facts)
    assert all(
        not f[q][lang].endswith(" ")
        for f in facts
        for q in ("two_hop", "hop1", "hop2")
        for lang in ("en", "msa", "masri")
    )


def test_aliases_belong_to_listed_countries():
    d = json.loads(REAL.read_text(encoding="utf-8"))
    assert set(d["country_aliases"]) <= {f["country"]["en"] for f in d["facts"]}


def test_dev_facts_do_not_overlap_the_real_list():
    real, dev = (json.loads(p.read_text(encoding="utf-8"))["facts"] for p in (REAL, DEV))
    assert dev[0] == real[0]  # Suez, already known from notebook 07
    assert not {f["country"]["en"] for f in dev[1:]} & {f["country"]["en"] for f in real}
