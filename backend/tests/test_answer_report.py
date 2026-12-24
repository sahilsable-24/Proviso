import httpx
import pytest
from groq import RateLimitError

from app.db.store import Match
from app.generation.llm import Reply
from app.generation.plain_rag import Answer, Citation
from evaluation import answer_report as r
from evaluation.datasets.cuad import Contract, Span
from evaluation.saved_replies import DailyLimitReached, SavedReplies

MARK = Span(100, "x" * 40)


def answer(status, citation=None, passage=(0, 50)):
    citations = [Citation(*citation, "")] if citation else []
    return Answer(status, "", citations, [], [Match(1, *passage, "", 0.5)], 10)


@pytest.mark.parametrize(("given", "marks", "expected"), [
    (answer("found", (130, 160)), [MARK], r.RIGHT_CLAUSE),
    (answer("found", (140, 160)), [MARK], r.OTHER_TEXT),
    (answer("not found", passage=(0, 50)), [MARK], r.SEARCH_MISS),
    (answer("not found", passage=(90, 200)), [MARK], r.MODEL_MISS),
    (answer("rejected"), [MARK], r.REJECTED),
    (answer("not found"), [], r.ADMITS),
    (answer("found", (0, 10)), [], r.ANSWERS_ANYWAY),
    (answer("rejected"), [], r.REJECTED),
])
def test_outcome(given, marks, expected):
    assert r.outcome(given, marks) == expected


def test_sample_is_fixed_balanced_and_never_repeats_a_contract():
    contracts = [
        Contract(str(n), "", {"A": [MARK] if n % 2 else [], "B": [MARK] if n % 3 else [], "C": [MARK]})
        for n in range(30)
    ]
    sample = r.choose_sample(contracts, each=2)
    assert sample == r.choose_sample(contracts[::-1], each=2)
    assert [bool(i.marks) for i in sample] == [True, True, False, False]
    assert len({i.contract.title for i in sample}) == 4


def test_likely_range():
    assert r.likely_range(20, 40) == pytest.approx((0.352, 0.648), abs=0.001)
    assert r.likely_range(0, 40)[0] == 0
    assert r.likely_range(40, 40)[1] == 1


def test_same_request_is_only_sent_once_even_after_a_restart(tmp_path):
    sent = []
    ask = lambda *request: sent.append(request) or Reply({"n": len(sent)}, 80)
    file = tmp_path / "replies.jsonl"
    first = SavedReplies(file, ask, sleep=lambda s: None)
    assert first("i", "m", {}) == first("i", "m", {})
    assert SavedReplies(file, ask, sleep=lambda s: None)("i", "m", {}).data == {"n": 1}
    assert first("i", "different", {}).data == {"n": 2}


def limited(retry_after):
    response = httpx.Response(429, headers={"retry-after": retry_after}, request=httpx.Request("POST", "http://x"))
    return RateLimitError("limit", response=response, body=None)


def test_waits_for_a_short_limit_and_stops_at_a_long_one(tmp_path):
    waits, errors = [], [limited("7")]

    def ask(*request):
        if errors:
            raise errors.pop()
        return Reply({}, 0)

    replies = SavedReplies(tmp_path / "r.jsonl", ask, sleep=waits.append)
    replies("i", "m", {})
    assert waits[0] == 8
    errors.append(limited("3000"))
    with pytest.raises(DailyLimitReached):
        replies("i", "other", {})
