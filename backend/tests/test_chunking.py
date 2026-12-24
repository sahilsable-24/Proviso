import re
import time

import pytest

from app.ingestion.chunking import chunk_by_clause


def one_each(words: list[str]) -> list[int]:
    """Pretend every word is one token, so sizes are easy to reason about."""
    return [1] * len(words)


def chunks(text: str, max_tokens: int = 40, min_tokens: int = 3) -> list[str]:
    return [c.text for c in chunk_by_clause(text, one_each, max_tokens, min_tokens)]


@pytest.mark.parametrize("second", [
    "2. Term. It lasts one year.",
    "2.1 Term. It lasts one year.",
    "ARTICLE II. TERM. It lasts one year.",
    "Section 2. Term. It lasts one year.",
])
@pytest.mark.parametrize("gap", ["\n", "\n\n   ", " "])  # own line, or inside a paragraph
def test_cuts_at_numbered_clauses(second, gap):
    first = "1. Fees. The buyer pays monthly."
    assert chunks(first + gap + second) == [first, second]


@pytest.mark.parametrize("text", [
    "The fees described in\nSection 5.2 of this Agreement are payable monthly.",
    "Payment is due within\n30 days of receipt of the invoice.",
    "The rights granted under\nArticle IV shall survive termination of this Agreement.",
])
def test_does_not_cut_at_a_reference_or_plain_number(text):
    assert chunks(text) == [text]


def test_heading_stays_with_its_clause():
    text = "ARTICLE IV\n\n4.1 Confidentiality. Each party keeps secrets."
    assert chunks(text) == [text]


def test_heading_stays_with_the_start_of_a_long_clause():
    heading = "ARTICLE I DEFINITIONS\n\n"
    pieces = chunks(heading + "1.1 Goods. " + "These are the goods. " * 30, min_tokens=5)
    assert len(pieces) > 1
    assert pieces[0].startswith(heading + "1.1 Goods.")


def test_long_clause_is_cut_at_a_sentence_end():
    sentence = "The supplier shall deliver all of the goods on time. "
    pieces = chunks("1. Delivery. " + sentence * 10)
    assert len(pieces) > 1
    assert all(p.endswith("time.") for p in pieces)


def test_long_clause_prefers_sub_items_to_sentences():
    item = "deliver goods. Then invoice for them on the same day.\n"
    pieces = chunks("The supplier shall:\n" + "".join(f"({letter}) {item}" for letter in "abcdefgh"))
    assert len(pieces) > 1
    assert all(re.match(r"\([b-h]\)", p) for p in pieces[1:])


@pytest.mark.parametrize("text", [
    "word " * 500,
    "_" * 5000,
    "1. A. " * 200,
    "  \n 1. Fees. Pay.\n\n\n(a) now;\n (b) later. " * 30,
])
def test_every_chunk_is_an_exact_slice_that_fits_and_nothing_is_lost(text):
    result = chunk_by_clause(text, one_each, 40, 3)
    assert all(text[c.start : c.end] == c.text for c in result)
    assert all(len(re.findall(r"\S{1,50}", c.text)) <= 40 for c in result)
    assert "".join("".join(c.text for c in result).split()) == "".join(text.split())


@pytest.mark.parametrize("text", ["", " \n\n "])
def test_empty_text_gives_no_chunks(text):
    assert chunks(text) == []


@pytest.mark.parametrize("text", [
    "A" + "\n" * 100_000,
    "A" + "\n" * 100_000 + "B",
    "A. " + " \n" * 100_000,
])
def test_long_runs_of_blank_space_are_not_slow(text):
    start = time.perf_counter()
    chunks(text)
    assert time.perf_counter() - start < 2
