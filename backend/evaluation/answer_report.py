"""How good are plain RAG's answers, and does it admit when a clause is missing?

Run from backend/:
    uv run --env-file ../.env --group models python -m evaluation.answer_report

Asks a fixed sample of development questions. Replies are saved, so stopping and
running again continues where it left off. Scoring compares citations with the
lawyers' marks in code; no language model grades another.
"""

import argparse
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from app.db.store import closest_chunks, connect
from app.generation import llm
from app.generation.plain_rag import PASSAGES, Answer, answer_from
from app.retrieval.embeddings import Embedder
from evaluation.datasets.cuad import Contract, Span
from evaluation.datasets.split import load_development
from evaluation.load_cuad import SOURCE
from evaluation.questions import QUESTIONS
from evaluation.saved_replies import DailyLimitReached, SavedReplies
from evaluation.search_report import rank_of

EACH_KIND = 40  # questions with the clause present, and the same number without
SAMPLE_SEED = 2026
RESULT_FILE = Path(__file__).parent / "results" / "answers_plain_rag.md"

RIGHT_CLAUSE = "cites a marked clause"
OTHER_TEXT = "cites other text"
SEARCH_MISS = "says not found: search missed it"
MODEL_MISS = "says not found: it was in the passages"
REJECTED = "rejected: no real quote"
ADMITS = "says not found"
ANSWERS_ANYWAY = "gives an answer with a real quote"
PRESENT_OUTCOMES = (RIGHT_CLAUSE, OTHER_TEXT, SEARCH_MISS, MODEL_MISS, REJECTED)
ABSENT_OUTCOMES = (ADMITS, ANSWERS_ANYWAY, REJECTED)


@dataclass(frozen=True)
class Item:
    contract: Contract
    clause_type: str

    @property
    def marks(self) -> list[Span]:
        return self.contract.clauses[self.clause_type]


def choose_sample(contracts: list[Contract], each: int = EACH_KIND) -> list[Item]:
    """Spread over clause types, and never use a contract twice."""
    chooser = random.Random(SAMPLE_SEED)
    unused = sorted(contracts, key=lambda c: c.title)
    sample = []
    for present in (True, False):
        types = sorted(contracts[0].clauses)
        chooser.shuffle(types)
        chosen = 0
        for clause_type in types:
            options = [c for c in unused if bool(c.clauses[clause_type]) is present]
            if options and chosen < each:
                contract = chooser.choice(options)
                unused.remove(contract)
                sample.append(Item(contract, clause_type))
                chosen += 1
    return sample


def outcome(answer: Answer, marks: Sequence[Span]) -> str:
    if answer.status == "rejected":
        return REJECTED
    if not marks:
        return ADMITS if answer.status == "not found" else ANSWERS_ANYWAY
    if answer.status == "found":
        touches = any(
            c.start < m.start + len(m.text) and m.start < c.end for c in answer.citations for m in marks
        )
        return RIGHT_CLAUSE if touches else OTHER_TEXT
    seen = [(p.start, p.end) for p in answer.passages]
    return MODEL_MISS if any(rank_of(m, seen) for m in marks) else SEARCH_MISS


def likely_range(hits: int, total: int) -> tuple[float, float]:
    """Where the true rate probably lies (95% Wilson interval)."""
    z, rate = 1.96, hits / total
    middle = (rate + z * z / (2 * total)) / (1 + z * z / total)
    spread = z / (1 + z * z / total) * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return max(0.0, middle - spread), min(1.0, middle + spread)


def report(results: list[tuple[Item, Answer]]) -> str:
    present = Counter(outcome(a, i.marks) for i, a in results if i.marks)
    absent = Counter(outcome(a, i.marks) for i, a in results if not i.marks)
    quotes = sum(len(a.citations) + len(a.failed_quotes) for _, a in results)
    failed = sum(len(a.failed_quotes) for _, a in results)
    tokens = sum(a.tokens for _, a in results) / len(results)
    lines = [
        "# Plain RAG answers (baseline)",
        "",
        f"{len(results)} development questions, each about a different contract. "
        f"Model {llm.MODEL}, top {PASSAGES} chunks, one request each.",
        "",
        "A small sample: the range shows where the true rate probably lies.",
    ]
    for title, counts, names in (
        ("Lawyers marked this clause", present, PRESENT_OUTCOMES),
        ("Lawyers marked nothing", absent, ABSENT_OUTCOMES),
    ):
        total = sum(counts.values())
        lines += ["", f"## {title} ({total})", "", "| Outcome | Count | Rate | Likely range |", "|---|---|---|---|"]
        for name in names:
            if total:
                low, high = likely_range(counts[name], total)
                lines.append(f"| {name} | {counts[name]} | {counts[name] / total:.0%} | {low:.0%} to {high:.0%} |")
    lines += [
        "",
        f"Quotes that are not in the contract: {failed} of {quotes}. "
        f"Average tokens per question: {tokens:.0f}.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only ask the first questions, and save no report")
    parser.add_argument("--details", action="store_true", help="show every question and answer")
    options = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    embedder, ask = Embedder(), SavedReplies()
    sample = choose_sample(load_development())
    results = []
    with connect() as connection:
        ids = dict(connection.execute("SELECT title, id FROM contracts WHERE source = %s", (SOURCE,)).fetchall())
        found = []
        for item in sample[: options.limit]:
            question = embedder.embed_question(QUESTIONS[item.clause_type])
            found.append(closest_chunks(connection, ids[item.contract.title], question, PASSAGES))
    for item, passages in zip(sample, found):
        try:
            answer = answer_from(QUESTIONS[item.clause_type], passages, ask)
        except DailyLimitReached as error:
            raise SystemExit(f"Groq's daily limit is used up, {error}. "
                             f"{len(results)} of {len(sample)} answers are saved; run again later.")
        results.append((item, answer))
        print(f"{len(results):>3}  {outcome(answer, item.marks):<40}{item.clause_type}", flush=True)
        if options.details:
            print(f"     {item.contract.title[:80]}\n     {answer.text}")
            print("".join(f'     quoted: "{" ".join(c.text.split())[:200]}"\n' for c in answer.citations))
            print("".join(f'     NOT IN THE CONTRACT: "{q[:200]}"\n' for q in answer.failed_quotes))

    print(f"\n{ask.requests} new requests\n")
    if options.limit is None:
        text = report(results)
        RESULT_FILE.write_text(text, encoding="utf-8", newline="\n")
        print(text)


if __name__ == "__main__":
    main()
