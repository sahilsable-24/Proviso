import pytest

from app.db.store import Match
from app.generation.llm import Reply
from app.generation.plain_rag import answer_from, locate

CONTRACT = "1. Fees are due monthly.\n\n9. This Agreement is governed by the\n  laws of “Ohio”."
FEES = Match(1, 0, 24, CONTRACT[0:24], 0.5)
LAW = Match(1, 26, len(CONTRACT), CONTRACT[26:], 0.8)


def model_says(found: bool, *quotes: str):
    return lambda instructions, message, schema: Reply(
        {"found": found, "answer": "Ohio law.", "quotes": list(quotes)}, tokens=10
    )


@pytest.mark.parametrize("quote", [
    "governed by the\n  laws of “Ohio”",
    'governed by the laws of "Ohio"',  # spacing and quote style may differ
])
def test_quote_is_found_at_its_place_in_the_contract(quote):
    citation = locate(quote, [FEES, LAW])
    assert CONTRACT[citation.start : citation.end] == citation.text == "governed by the\n  laws of “Ohio”"


@pytest.mark.parametrize("quote", [
    "governed by the laws of Texas",
    "governed by ... Ohio",
    "due monthly. 9. This Agreement",  # runs across two passages
    "the laws",  # too short to prove anything
    "",
])
def test_invented_or_altered_quotes_are_not_found(quote):
    assert locate(quote, [FEES, LAW]) is None


def test_answer_with_a_real_quote_is_found():
    answer = answer_from("Which law?", [FEES, LAW], model_says(True, "This Agreement is governed by the laws"))
    assert answer.status == "found"
    assert len(answer.citations) == 1


def test_bad_quotes_are_dropped_and_reported():
    answer = answer_from("Which law?", [LAW], model_says(True, "This Agreement is governed", "laws of New York"))
    assert answer.status == "found"
    assert answer.failed_quotes == ["laws of New York"]


@pytest.mark.parametrize("quotes", [[], ["governed by the laws of Texas"]])
def test_answer_without_any_real_quote_is_rejected(quotes):
    assert answer_from("Which law?", [LAW], model_says(True, *quotes)).status == "rejected"


def test_not_found():
    answer = answer_from("Any audit rights?", [FEES], model_says(False))
    assert (answer.status, answer.citations) == ("not found", [])
