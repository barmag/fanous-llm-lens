"""The rules that turn 39 numbers into holds / doesn't hold / can't tell."""

import numpy as np
import pytest

zeros, ones, row = np.zeros, np.ones, np.r_


@pytest.mark.parametrize(
    "x,delta,kind,want,survives",
    [
        (row[ones(20), zeros(19)], 0.05, "present", "holds", True),  # a clear effect
        (zeros(39), 0.05, "present", "doesn't hold", True),  # no effect
        (row[ones(11), -ones(8), zeros(20)], 0.05, "present", "can't tell", None),  # a noisy one
        (row[-ones(20), zeros(19)], 0.05, "present", "doesn't hold", True),  # the other way
        (row[ones(5), zeros(34)], 0.05, "present", "holds", False),  # fails the strict interval
        (row[1, -1, zeros(37)], 0.10, "level", "holds", False),
        (row[ones(10), zeros(29)], 0.10, "level", "doesn't hold", True),
        (row[ones(10), -ones(8), zeros(21)], 0.10, "level", "can't tell", None),
        (zeros(39), 1, "absent", "holds", True),
        (3 * ones(39), 1, "absent", "doesn't hold", True),
        (row[6 * ones(5), zeros(34)], 1, "absent", "can't tell", None),
    ],
)
def test_verdicts_on_invented_data(lib, x, delta, kind, want, survives):
    v = lib["verdict"]([x], delta, kind)
    assert (v["verdict"], v["survives"], v["n"]) == (want, survives, 39)


def test_rounding_luck_widens_the_interval(lib):
    facts = np.random.default_rng(1).normal(0.5, 0.2, (39, 1))
    positions = facts + np.array([[-1.5, 1.5, -1.0, 1.0]])
    assert lib["verdict"]([np.repeat(facts, 4, 1)], 0.25, "present")["verdict"] == "holds"
    assert lib["verdict"]([positions], 0.25, "present")["verdict"] == "can't tell"


def test_terms_are_added(lib):
    a, b = np.full((39, 4), 3.0), np.full((39, 4), -1.0)
    assert lib["bootstrap_interval"]([a, b]) == pytest.approx((2.0, 2.0, 2.0))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_refuses_missing_scores(lib, bad):
    with pytest.raises(ValueError, match="missing or infinite"):
        lib["verdict"]([np.array([1.0, bad, 0.0])], 0.05, "present")


def test_refuses_terms_about_different_facts(lib):
    with pytest.raises(ValueError, match="same facts"):
        lib["bootstrap_interval"]([np.zeros(39), np.zeros(38)])


def test_ten_claims_give_fourteen_verdicts(lib):
    claims = lib["CLAIMS"]
    assert [c["id"] for c in claims] == [f"C{i}" for i in range(1, 11)]
    assert sum(len(c["models"]) for c in claims) == 14
    assert {c["id"]: c["delta"] for c in claims} == {
        "C1": 0.10,
        "C2": 0.05,
        "C3": 1,
        "C4": 1,
        "C5": 0.5,
        "C6": 1,
        "C7": 0.25,
        "C8": 0.25,
        "C9": 0.25,
        "C10": 0.25,
    }
    assert {c["id"] for c in claims if c["kind"] != "present"} == {"C1", "C6"}
