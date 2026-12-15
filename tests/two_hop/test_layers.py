"""Reading English and Arabic names at every layer."""

import numpy as np
import pytest


def test_common_piece_is_corrected(lib):
    s = np.zeros((3, 2, 3))
    s[:, :, 2] = 5  # name 2's piece is likely after any prompt
    s[0, :, 0] = s[1, :, 1] = 2
    s[2, :, 2] = 7
    own = [0, 1, 2]
    assert lib["ranks_first"](s, own).tolist() == [[False] * 2, [False] * 2, [True] * 2]
    assert lib["ranks_first"](lib["correct_common"](s, own), own).all()


def test_correction_uses_only_the_other_prompts(lib):
    s = np.zeros((4, 1, 1))
    s[:, 0, 0] = [9, 1, 2, 3]  # prompt 0 is this name's own question
    assert lib["correct_common"](s, [0])[0, 0, 0] == pytest.approx(9 - 2)


def test_a_tie_is_not_first(lib):
    assert not lib["ranks_first"](np.zeros((2, 1, 2)), [0, 1]).any()


def test_english_lead_uses_second_half_without_output(lib):
    en, ar = np.zeros((1, 8), bool), np.zeros((1, 8), bool)
    en[0, [1, 4, 5, 6, 7]] = True  # layer 1 is too early, layer 7 is the output
    ar[0, [6, 7]] = True  # at layer 6 both are first, so nobody leads
    assert lib["english_lead"](en, ar).tolist() == [2]
    assert lib["english_lead"](ar, en).tolist() == [-2]


def test_usable_capitals_need_unshared_pieces(lib, stub_tok):
    names = [("Alpha", "سيول"), ("Beta", "سيدني"), ("Gamma", "روما")]  # the first two share س
    data = {
        "facts": [
            {"id": f"t{i}", "second_hop": "capital", "answers": {"en": [en], "ar": [ar]}}
            for i, (en, ar) in enumerate(names)
        ]
    }
    assert list(lib["usable_capitals"](stub_tok, data)) == ["Gamma"]
