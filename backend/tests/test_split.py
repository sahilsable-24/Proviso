import json

import pytest

from evaluation.datasets import split
from evaluation.datasets.cuad import Contract


def words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{n}" for n in range(count))


BASE = words("a", 60)
AMENDED = BASE + " " + words("b", 60)  # contains all of BASE
FURTHER = words("b", 60) + " " + words("c", 60)  # shares wording with AMENDED only
UNRELATED = words("z", 60)


def test_related_contracts_are_grouped_even_through_a_third():
    groups = split.group_related([BASE, UNRELATED, AMENDED, FURTHER])
    assert sorted(sorted(g) for g in groups) == [[0, 2, 3], [1]]


def test_identical_short_texts_are_grouped():
    assert split.group_related(["too short", "other", "too short"]) == [[0, 2], [1]]


def test_side_does_not_depend_on_order():
    contracts = [Contract(str(n), words(f"w{n}x", 30), {}) for n in range(200)]
    chosen = split.choose_test_titles(contracts)
    assert chosen == split.choose_test_titles(contracts[::-1])
    assert 20 <= len(chosen) <= 60  # about 20% of 200


def test_loading_keeps_the_sides_apart(monkeypatch, tmp_path):
    saved = tmp_path / "split.json"
    saved.write_text(json.dumps({"test": ["B"]}), encoding="utf-8")
    monkeypatch.setattr(split, "SPLIT_FILE", saved)
    monkeypatch.setattr(split, "load", lambda: [Contract("A", "", {}), Contract("B", "", {})])
    assert [c.title for c in split.load_development()] == ["A"]
    assert [c.title for c in split.load_test(for_final_scores=True)] == ["B"]
    with pytest.raises(ValueError):
        split.load_test(for_final_scores=False)
