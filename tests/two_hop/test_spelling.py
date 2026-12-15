"""Arabic spelling rules and the lists of possible answers."""

import pytest


def test_spellings_cover_each_rule(lib):
    s = lib["spellings"]
    assert set(s("القاهرة")) == {"القاهرة", "القاهره"}
    assert set(s("سوريا")) == {"سوريا", "سورية", "سوريه"}
    assert set(s("أوسلو")) == {"أوسلو", "إوسلو", "آوسلو", "اوسلو"}
    assert s("المجر") == ["المجر"]
    assert len(s("أبوظبي")) == 8 and len(s("إسلام آباد")) == 16


def test_listed_spelling_comes_first(lib, facts):
    for f in facts["facts"]:
        assert lib["spellings"](f["answers"]["ar"][0])[0] == f["answers"]["ar"][0]


def test_alef_forms_leave_the_ending_alone(lib):
    assert set(lib["alef_forms"]("أنقرة")) == {"أنقرة", "إنقرة", "آنقرة", "انقرة"}


def test_norm_name_joins_variants(lib):
    n = lib["norm_name"]
    assert n("إندونيسيا") == n("اندونيسيا")
    assert n("سورية") == n("سوريا")
    assert n("القاهرة") == n("القاهره")
    assert n("سوريا") != n("السودان")


@pytest.mark.parametrize(
    "kind,script,answers,total",
    [
        ("capital", "en", 40, 41),
        ("capital", "ar", 40, 104),
        ("language", "en", 20, 22),
        ("language", "ar", 20, 132),
        ("country", "en", 44, 52),
        ("country", "ar", 44, 208),
    ],
)
def test_candidate_counts(lib, facts, kind, script, answers, total):
    c = lib["candidate_names"](facts, kind, script)
    lib["check_no_shared"](c)
    assert (len(c), sum(map(len, c.values()))) == (answers, total)


def test_every_question_has_its_right_answer_among_the_candidates(lib, facts):
    for f in facts["facts"]:
        for question in ("two_hop", "hop1", "hop2"):
            kind, key = lib["right_answer"](f, question)
            assert key in lib["candidate_names"](facts, kind, "ar")


def test_shared_spelling_names_both(lib):
    with pytest.raises(ValueError, match=r"Cairo.*Giza|Giza.*Cairo"):
        lib["check_no_shared"]({"Cairo": ["x"], "Giza": ["x"]})


@pytest.mark.parametrize(
    "text,state",
    [
        (" القاهرة", "whole"),
        (" القاهره", "whole"),
        (" الق", "part"),
        (" ", "part"),
        (" القدس", "no"),
        (" القاهرة ال", "no"),
    ],
)
def test_spelling_state(lib, text, state):
    assert lib["spelling_state"](text, "القاهرة") == state


def test_spelling_state_accepts_a_changed_ending_midway(lib):
    assert lib["spelling_state"](" اسلام", "إسلام آباد") == "part"
    assert lib["spelling_state"](" سوريه", "سوريا") == "whole"
    assert lib["spelling_state"](" أوسلا", "أوسلو") == "no"
