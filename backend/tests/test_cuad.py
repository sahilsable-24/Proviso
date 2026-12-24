import pytest

from evaluation.datasets.cuad import Span, misplaced, parse


def raw_contract(start: int, paragraphs: int = 1) -> dict:
    paragraph = {
        "context": "This Agreement is governed by the laws of Ohio.",
        "qas": [
            {"id": "ACME__SUPPLY__Governing Law", "answers": [{"answer_start": start, "text": "laws of Ohio"}]},
            {"id": "ACME__SUPPLY__Audit Rights", "answers": []},
        ],
    }
    return {"data": [{"title": "ACME__SUPPLY", "paragraphs": [paragraph] * paragraphs}]}


def test_parse_keeps_marks_and_missing_clauses():
    [contract] = parse(raw_contract(start=34))
    assert contract.title == "ACME__SUPPLY"
    assert contract.clauses == {"Governing Law": [Span(34, "laws of Ohio")], "Audit Rights": []}


def test_parse_rejects_unexpected_shape():
    with pytest.raises(ValueError):
        parse(raw_contract(start=34, paragraphs=2))


@pytest.mark.parametrize(("start", "count"), [(34, 0), (33, 1)])
def test_misplaced_marks_are_found(start, count):
    [contract] = parse(raw_contract(start))
    assert len(misplaced(contract)) == count
