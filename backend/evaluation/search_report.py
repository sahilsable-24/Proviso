"""How often does search find the clause a lawyer marked?

Run from backend/:
    uv run --env-file ../.env --group models python -m evaluation.search_report

Development contracts only, and no language model, so it uses no Groq requests.
Only counts contracts that have the clause: it says nothing about spotting that
a clause is missing.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from app.db.store import connect, to_vector
from app.retrieval.embeddings import Embedder
from evaluation.datasets.cuad import Span
from evaluation.datasets.split import load_development
from evaluation.load_cuad import SOURCE
from evaluation.questions import QUESTIONS

DEPTHS = (1, 3, 5, 10, 20)
USED_BY_PLAIN_RAG = 5
RESULT_FILE = Path(__file__).parent / "results" / "search_by_meaning.md"

Position = tuple[int, int]  # start and end of a chunk in its contract


@dataclass(frozen=True)
class Check:
    clause_type: str
    ranks: list[int | None]  # for each mark: rank of the first chunk showing it, or None

    def found_any(self, depth: int) -> bool:
        return any(rank is not None and rank <= depth for rank in self.ranks)

    def share_found(self, depth: int) -> float:
        return mean(rank is not None and rank <= depth for rank in self.ranks)


def shows(chunk: Position, mark: Span) -> bool:
    """True if the chunk holds at least half of the mark, or lies wholly inside a long one."""
    start, end = mark.start, mark.start + len(mark.text)
    overlap = min(chunk[1], end) - max(chunk[0], start)
    return overlap > 0 and (overlap * 2 >= end - start or overlap == chunk[1] - chunk[0])


def rank_of(mark: Span, results: Sequence[Position]) -> int | None:
    return next((rank for rank, chunk in enumerate(results, start=1) if shows(chunk, mark)), None)


def search_all(connection, embedding: Sequence[float]) -> dict[str, list[Position]]:
    """The closest chunks of every contract, best first, by contract title."""
    rows = connection.execute(
        """SELECT title, start_char, end_char FROM (
               SELECT title, start_char, end_char, row_number() OVER (
                   PARTITION BY contract_id ORDER BY embedding <=> %s::vector) AS rank
               FROM chunks JOIN contracts ON contracts.id = contract_id WHERE source = %s
           ) AS ranked WHERE rank <= %s ORDER BY title, rank""",
        (to_vector(embedding), SOURCE, max(DEPTHS)),
    )
    results = defaultdict(list)
    for title, start, end in rows:
        results[title].append((start, end))
    return results


def report(checks: list[Check], chunk_counts: list[int]) -> str:
    marks = sum(len(c.ranks) for c in checks)
    small = mean(count <= USED_BY_PLAIN_RAG for count in chunk_counts)
    lines = [
        "# Search by meaning only (baseline)",
        "",
        f"{len(chunk_counts)} development contracts, {len(checks)} checks where the clause exists, "
        f"{marks} marks. Plain RAG reads the top {USED_BY_PLAIN_RAG}.",
        "",
        "| Results read | At least one mark found | Share of all marks found |",
        "|---|---|---|",
    ]
    for depth in DEPTHS:
        lines.append(f"| {depth} | {mean(c.found_any(depth) for c in checks):.1%} "
                     f"| {mean(c.share_found(depth) for c in checks):.1%} |")
    lines += [
        "",
        f"{small:.0%} of the contracts have {USED_BY_PLAIN_RAG} chunks or fewer, "
        "so search cannot miss in them.",
        "",
        "At least one mark found, by clause type, hardest first:",
        "",
        "| Clause type | Contracts | Top 5 | Top 20 |",
        "|---|---|---|---|",
    ]
    by_type = defaultdict(list)
    for check in checks:
        by_type[check.clause_type].append(check)
    for name, group in sorted(by_type.items(), key=lambda i: mean(c.found_any(5) for c in i[1])):
        lines.append(f"| {name} | {len(group)} | {mean(c.found_any(5) for c in group):.0%} "
                     f"| {mean(c.found_any(20) for c in group):.0%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    contracts = load_development()
    if set(QUESTIONS) != set(contracts[0].clauses):
        raise ValueError("QUESTIONS must cover exactly the clause types in CUAD")

    embedder = Embedder()
    checks = []
    with connect() as connection:
        chunk_counts = [n for (n,) in connection.execute(
            "SELECT count(*) FROM chunks JOIN contracts ON contracts.id = contract_id "
            "WHERE source = %s GROUP BY contract_id", (SOURCE,))]
        if len(chunk_counts) != len(contracts):
            raise ValueError("Not every development contract is loaded; run evaluation.load_cuad")
        for clause_type, question in QUESTIONS.items():
            results = search_all(connection, embedder.embed_question(question))
            for contract in contracts:
                if marks := contract.clauses[clause_type]:
                    ranks = [rank_of(mark, results[contract.title]) for mark in marks]
                    checks.append(Check(clause_type, ranks))

    text = report(checks, chunk_counts)
    RESULT_FILE.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
