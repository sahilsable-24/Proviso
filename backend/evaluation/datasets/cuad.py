"""Download, check and load CUAD: commercial contracts with clauses marked by lawyers.

Run from backend/:  uv run python -m evaluation.datasets.cuad

CUAD v1 by The Atticus Project, Inc., licensed CC BY 4.0 (arXiv:2103.06268).
"""

import hashlib
import json
import statistics
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REVISION = "a3c393f5d103fd0c516374e4fdff676c8176dcb1"
URL = f"https://huggingface.co/datasets/theatticusproject/cuad/resolve/{REVISION}/CUAD_v1/CUAD_v1.json"
SHA256 = "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"
PATH = Path(__file__).resolve().parents[3] / "data" / "cuad" / "CUAD_v1.json"


@dataclass(frozen=True)
class Span:
    """A piece of contract text that a lawyer marked."""

    start: int
    text: str


@dataclass(frozen=True)
class Contract:
    title: str
    text: str
    clauses: dict[str, list[Span]]  # clause type -> marks; an empty list means "not in this contract"


def download() -> None:
    """Fetch the file once, and refuse it if it is not the exact version we expect."""
    if PATH.exists() and is_expected(PATH.read_bytes()):
        return
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read()
    if not is_expected(content):
        raise ValueError("CUAD download does not match the expected checksum")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_bytes(content)


def is_expected(content: bytes) -> bool:
    return hashlib.sha256(content).hexdigest() == SHA256


def parse(raw: dict) -> list[Contract]:
    contracts = []
    for item in raw["data"]:
        if len(item["paragraphs"]) != 1:
            raise ValueError(f"{item['title']}: expected one block of text")
        paragraph = item["paragraphs"][0]
        clauses = {}
        for question in paragraph["qas"]:
            clause_type = question["id"].rsplit("__", 1)[1]
            clauses[clause_type] = [
                Span(answer["answer_start"], answer["text"]) for answer in question["answers"]
            ]
        contracts.append(Contract(item["title"], paragraph["context"], clauses))
    return contracts


def load() -> list[Contract]:
    return parse(json.loads(PATH.read_text(encoding="utf-8")))


def misplaced(contract: Contract) -> list[Span]:
    """Marks whose position does not point at their own text."""
    return [
        span
        for spans in contract.clauses.values()
        for span in spans
        if contract.text[span.start : span.start + len(span.text)] != span.text
    ]


def main() -> None:
    download()
    contracts = load()
    words = [len(c.text.split()) for c in contracts]
    present = Counter(name for c in contracts for name, spans in c.clauses.items() if spans)
    types = {name for c in contracts for name in c.clauses}

    print(f"Contracts:        {len(contracts)} ({len({c.title for c in contracts})} different titles, "
          f"{len({c.text for c in contracts})} different texts)")
    print(f"Clause types:     {len(types)}")
    print(f"Marks by lawyers: {sum(len(s) for c in contracts for s in c.clauses.values())}")
    print(f"Misplaced marks:  {sum(len(misplaced(c)) for c in contracts)}")
    print(f"Words:            median {statistics.median(words):.0f}, "
          f"shortest {min(words)}, longest {max(words)}")
    answered = sum(present.values())
    print(f"Clause present:   {answered} of {len(contracts) * len(types)} contract-and-type checks "
          f"({answered / (len(contracts) * len(types)):.0%})\n")
    print("Contracts containing each clause type:")
    for name in sorted(types, key=lambda n: -present[n]):
        print(f"  {name:<36}{present[name]:>4}")


if __name__ == "__main__":
    main()
