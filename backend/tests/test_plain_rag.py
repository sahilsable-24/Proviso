import time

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


PAGED = "The Buyer shall not, without\n\n12\n\nSource: ACME, 10-K, 1/2/2020\n\nconsent, sell the Goods to any person."


@pytest.mark.parametrize(("quote", "expected"), [
    # skipped words come back, so a hidden "not" is always shown
    ("The Buyer shall ... sell the Goods to any person", PAGED[:-1]),
    ('"sell the Goods to ..."', "sell the Goods to"),
    ("The Buyer shall not, without consent, sell the Goods", PAGED[: PAGED.index(" to any")]),
])
def test_shortened_quotes_and_page_breaks_give_the_full_original(quote, expected):
    assert locate(quote, [Match(1, 0, len(PAGED), PAGED, 0.5)]).text == expected


@pytest.mark.parametrize("quote", [
    "The Buyer shall ... sell the Goods to nobody",  # one part is invented
    "sell the Goods ... The Buyer shall",  # wrong order
    "The Buyer shall ... Goods",  # a part too short to prove anything
    "The Buyer shall not, without 14 consent",  # a number that is not there
    "uyer shall not, without",  # starts inside a word
])
def test_shortened_quotes_must_still_be_real(quote):
    assert locate(quote, [Match(1, 0, len(PAGED), PAGED, 0.5)]) is None


def test_quote_check_is_quick_on_awkward_text():
    text = "a \n" * 20_000
    start = time.perf_counter()
    assert locate("a a a b", [Match(1, 0, len(text), text, 0.5)]) is None
    assert time.perf_counter() - start < 2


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
