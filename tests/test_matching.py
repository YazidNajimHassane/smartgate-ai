from __future__ import annotations

from logic.matching import edit_distance


def test_edit_distance_identical():
    assert edit_distance("27549أ34", "27549أ34") == 0


def test_edit_distance_one_substitution():
    assert edit_distance("27549أ34", "27549أ35") == 1


def test_edit_distance_one_insertion():
    assert edit_distance("27549أ34", "27549أ344") == 1


def test_edit_distance_one_deletion():
    assert edit_distance("27549أ34", "27549أ3") == 1


def test_edit_distance_completely_different():
    assert edit_distance("ABC", "XYZ") == 3


def test_edit_distance_empty():
    assert edit_distance("", "ABC") == 3
    assert edit_distance("ABC", "") == 3
