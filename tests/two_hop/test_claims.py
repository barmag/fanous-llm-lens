"""Each claim's number must be positive when the claim is true. Checked on invented tables."""

import itertools

import numpy as np
import pandas as pd
import pytest

MODELS = {"gemma": 26, "base": 36, "earth": 36}
LANGS = ("en", "msa", "masri")
CAPITALS = [f"h{i:02d}" for i in range(1, 41)]
LANGUAGES = [f"h{i:02d}" for i in range(41, 61)]


def fake_tables(
    lib,
    *,
    masri_wrong=0,
    msa_english_layers=0,
    base_english_layers=0,
    masri_marks=0,
    gemma_int4_masri_loss=0.0,
    base_int4_masri_loss=0.0,
    arabic_unreadable=False,
):
    """Sixty questions on which nothing differs, except for the effects asked for."""
    answers = pd.DataFrame(
        [
            {
                "model": m,
                "question": "two_hop",
                "lang": lang,
                "id": i,
                "log_odds": 1.0,
                "second_hop": "capital" if i in CAPITALS else "language",
                "right": not (
                    m == "gemma" and lang == "masri" and i in CAPITALS[1 : 1 + masri_wrong]
                ),
            }
            for m, lang, i in itertools.product(MODELS, LANGS, CAPITALS + LANGUAGES)
        ]
    )
    leads, tops = [], []
    for (m, n), lang in itertools.product(MODELS.items(), LANGS):
        english = (
            {"gemma": msa_english_layers, "base": base_english_layers, "earth": 0}[m]
            if lang == "msa"
            else 0
        )
        for i, layer in itertools.product(CAPITALS, range(n)):
            leads.append(
                {
                    "model": m,
                    "lang": lang,
                    "id": i,
                    "layer": layer,
                    "first_en": n // 2 <= layer < n // 2 + english,
                    "first_ar": layer == n - 1 and not arabic_unreadable,
                }
            )
            tops.append(
                {
                    "model": m,
                    "lang": lang,
                    "id": i,
                    "layer": layer,
                    "question_mark": lang == "masri" and 20 <= layer < 20 + masri_marks,
                }
            )
    versions = [("int8", 0), *itertools.product(("int4", "nf4"), (0, 16, 32, 48))]
    lost = {"gemma": gemma_int4_masri_loss, "base": base_int4_masri_loss, "earth": 0.0}
    rounded = pd.DataFrame(
        [
            {
                "model": m,
                "how": how,
                "shift": shift,
                "lang": lang,
                "id": i,
                "right": True,
                "log_odds": 1.0 - (lost[m] if how == "int4" and lang == "masri" else 0.0),
            }
            for m, (how, shift), lang, i in itertools.product(MODELS, versions, LANGS, CAPITALS)
        ]
    )
    return lib["Tables"](
        answers=answers, leads=pd.DataFrame(leads), tops=pd.DataFrame(tops), rounded=rounded
    )


def verdict_of(lib, claim, model, tables):
    table = lib["all_verdicts"](tables).set_index(["claim", "model"])
    return table.loc[(claim, model), "verdict"]


@pytest.mark.parametrize(
    "claim,model,effect",
    [
        ("C2", "gemma", {"masri_wrong": 20}),
        ("C3", "gemma", {"msa_english_layers": 4}),
        ("C4", "gemma", {"msa_english_layers": 4}),
        ("C5", "gemma", {"masri_marks": 3}),
        ("C7", "gemma", {"gemma_int4_masri_loss": 1.0}),
        ("C8", "gemma", {"gemma_int4_masri_loss": 1.0}),
        ("C9", "base", {"gemma_int4_masri_loss": 1.0}),
        ("C9", "earth", {"gemma_int4_masri_loss": 1.0}),
        ("C10", "gemma", {"gemma_int4_masri_loss": 1.0}),
    ],
)
def test_claim_holds_only_when_the_effect_is_there(lib, claim, model, effect):
    assert verdict_of(lib, claim, model, fake_tables(lib)) == "doesn't hold"
    assert verdict_of(lib, claim, model, fake_tables(lib, **effect)) == "holds"


def test_tiny_aya_losing_more_goes_against_c9(lib):
    t = fake_tables(lib, gemma_int4_masri_loss=1.0, base_int4_masri_loss=2.0)
    assert verdict_of(lib, "C9", "base", t) == "doesn't hold"


def test_level_and_absent_claims(lib):
    assert verdict_of(lib, "C1", "gemma", fake_tables(lib)) == "holds"
    assert verdict_of(lib, "C6", "base", fake_tables(lib)) == "holds"
    assert verdict_of(lib, "C6", "base", fake_tables(lib, base_english_layers=4)) == "doesn't hold"


def test_only_the_39_capitals_without_suez_count(lib):
    t = fake_tables(lib, masri_wrong=20)
    for c in lib["CLAIMS"]:
        for m in c["models"]:
            assert {len(x) for x in lib["claim_terms"](c["id"], m, t)} == {39}
    only_suez = fake_tables(lib)
    suez = (only_suez.answers.id == "h01") & (only_suez.answers.lang == "masri")
    only_suez.answers.loc[suez, "right"] = False
    assert np.all(lib["claim_terms"]("C2", "gemma", only_suez)[0] == 0)


def test_unreadable_arabic_means_cant_tell(lib):
    t = fake_tables(lib, msa_english_layers=4, arabic_unreadable=True)
    for claim, model in (("C3", "gemma"), ("C4", "gemma"), ("C6", "base")):
        assert verdict_of(lib, claim, model, t) == "can't tell"
    assert verdict_of(lib, "C1", "gemma", t) == "holds"  # the others are not affected


def test_tables_survive_being_saved(lib, tmp_path):
    t = fake_tables(lib, msa_english_layers=4, gemma_int4_masri_loss=1.0)
    for name, table in (
        ("answers", t.answers),
        ("leads", t.leads),
        ("layer_tops", t.tops),
        ("rounded", t.rounded),
    ):
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    again = lib["all_verdicts"](lib["load_tables"](tmp_path))
    pd.testing.assert_frame_equal(again, lib["all_verdicts"](t))


def test_leave_one_out_names_the_questions_a_verdict_rests_on(lib):
    """Four wrong answers are just enough for C2. Without any one of them, it is no longer sure."""
    t = fake_tables(lib, masri_wrong=4)
    assert verdict_of(lib, "C2", "gemma", t) == "holds"
    again = lib["leave_one_out"](t)
    c2 = again[(again.claim == "C2") & (again.model == "gemma")].set_index("left_out").verdict
    assert sorted(c2.index) == CAPITALS[1:]
    assert sorted(c2[c2 != "holds"].index) == ["h02", "h03", "h04", "h05"]
    assert set(c2[c2 != "holds"]) == {"can't tell"}


@pytest.mark.parametrize("claim,model,table", [("C6", "base", "leads"), ("C5", "gemma", "tops")])
@pytest.mark.parametrize("damage", ["a layer is gone", "one score is gone", "one question is gone"])
def test_missing_layer_scores_are_refused(lib, claim, model, table, damage):
    t = fake_tables(lib)
    scores = getattr(t, table)
    gone = (scores.model == model) & (scores.lang == "msa")
    if damage != "one question is gone":
        gone &= scores.layer == 21
    if damage != "a layer is gone":
        gone &= scores.id == "h05"
    setattr(t, table, scores[~gone])
    with pytest.raises(ValueError, match="missing"):
        lib["claim_terms"](claim, model, t)


def test_empty_layer_scores_are_refused(lib):
    """An empty cell must not be read as True."""
    t = fake_tables(lib)
    t.leads["first_en"] = t.leads.first_en.astype(object)
    t.leads.loc[
        (t.leads.model == "base") & (t.leads.lang == "msa") & (t.leads.layer == 20), "first_en"
    ] = np.nan
    with pytest.raises(ValueError, match="missing"):
        lib["claim_terms"]("C6", "base", t)


def test_other_random_draws_move_the_interval_but_not_the_average(lib):
    t = fake_tables(lib)
    t.rounded["log_odds"] += np.random.default_rng(1).normal(size=len(t.rounded))
    table = {seed: lib["all_verdicts"](t, seed=seed) for seed in (0, 1, 2, 3)}
    assert table[0].equals(lib["all_verdicts"](t))
    assert all(table[0]["mean"].equals(other["mean"]) for other in table.values())
    assert any(not table[0]["lo_strict"].equals(table[s]["lo_strict"]) for s in (1, 2, 3))
