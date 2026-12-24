import pytest

from evaluation.datasets.cuad import Span
from evaluation.search_report import Check, rank_of, report, shows

MARK = Span(100, "x" * 40)  # characters 100 to 140


@pytest.mark.parametrize(("chunk", "expected"), [
    ((90, 200), True),  # holds all of it
    ((120, 200), True),  # holds exactly half
    ((121, 200), False),  # holds less than half
    ((110, 115), True),  # a small chunk wholly inside a long mark
    ((140, 200), False),  # only touches the end
    ((0, 50), False),
])
def test_shows(chunk, expected):
    assert shows(chunk, MARK) is expected


def test_rank_is_the_first_chunk_that_shows_the_mark():
    assert rank_of(MARK, [(0, 50), (90, 200), (100, 140)]) == 2
    assert rank_of(MARK, [(0, 50)]) is None
    assert rank_of(MARK, []) is None


def test_depths():
    check = Check("Insurance", [2, 7, None])
    assert [check.found_any(d) for d in (1, 2, 20)] == [False, True, True]
    assert [check.share_found(d) for d in (1, 2, 7, 20)] == pytest.approx([0, 1 / 3, 2 / 3, 2 / 3])


def test_report_numbers():
    text = report([Check("Insurance", [1]), Check("Parties", [None])], chunk_counts=[3, 30])
    assert "| 5 | 50.0% | 50.0% |" in text
    assert "50% of the contracts have 5 chunks or fewer" in text
    assert text.index("| Parties | 1 | 0% | 0% |") < text.index("| Insurance | 1 | 100% | 100% |")
