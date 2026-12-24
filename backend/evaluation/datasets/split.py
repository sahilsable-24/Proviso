"""Split CUAD into development contracts and a held-out test set.

Recreate the saved split, from backend/:  uv run python -m evaluation.datasets.split

Contracts that share a lot of wording (amendments, refiled versions, common
templates) always go to the same side, so the test set holds no near-copies of
contracts we tuned on. The saved list in cuad_split.json is what counts.
"""

import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from evaluation.datasets.cuad import Contract, download, load

PHRASE_WORDS = 8
RELATED_SHARE = 0.2  # related if 20% of the shorter contract's phrases are in the other
TEST_PERCENT = 20
SPLIT_FILE = Path(__file__).with_name("cuad_split.json")


def phrases(text: str) -> set[int]:
    """Every run of 8 words, as numbers to save memory."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(tuple(words[i : i + PHRASE_WORDS])) for i in range(len(words) - PHRASE_WORDS + 1)}


def shared_wording(texts: list[str]) -> dict[tuple[int, int], float]:
    """For each pair with common phrases: the share of the shorter text found in the other."""
    found_in = defaultdict(list)
    sizes = []
    for number, text in enumerate(texts):
        found = phrases(text)
        sizes.append(len(found))
        for phrase in found:
            found_in[phrase].append(number)
    common = Counter()
    for numbers in found_in.values():
        common.update(combinations(numbers, 2))
    return {(a, b): count / min(sizes[a], sizes[b]) for (a, b), count in common.items()}


def group_related(texts: list[str]) -> list[list[int]]:
    """Group texts so that any two related ones, directly or through a third, are together."""
    parent = list(range(len(texts)))

    def root(n: int) -> int:
        while parent[n] != n:
            n = parent[n]
        return n

    first_seen = {}
    for number, text in enumerate(texts):  # identical texts, even very short ones
        parent[number] = first_seen.setdefault(text, number)
    for (a, b), share in shared_wording(texts).items():
        if share >= RELATED_SHARE:
            parent[root(a)] = root(b)

    groups = defaultdict(list)
    for number in range(len(texts)):
        groups[root(number)].append(number)
    return list(groups.values())


def is_test_group(texts: list[str]) -> bool:
    """Pick a side from the contracts' own wording, so order and reruns do not matter."""
    fingerprint = min(hashlib.sha256(text.encode()).hexdigest() for text in texts)
    return int(fingerprint, 16) % 100 < TEST_PERCENT


def choose_test_titles(contracts: list[Contract]) -> list[str]:
    texts = [c.text for c in contracts]
    return sorted(
        contracts[n].title
        for group in group_related(texts)
        if is_test_group([texts[n] for n in group])
        for n in group
    )


def test_titles() -> set[str]:
    return set(json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["test"])


def load_development() -> list[Contract]:
    held_out = test_titles()
    return [c for c in load() if c.title not in held_out]


def load_test(*, for_final_scores: bool) -> list[Contract]:
    """The held-out contracts. Never look at these while building or tuning."""
    if not for_final_scores:
        raise ValueError("The test set is only for final scores; use load_development()")
    held_out = test_titles()
    return [c for c in load() if c.title in held_out]


def main() -> None:
    download()
    titles = choose_test_titles(load())
    content = json.dumps({"test": titles}, indent=1, ensure_ascii=False) + "\n"
    if SPLIT_FILE.exists():
        same = set(titles) == test_titles()
        print("Saved split", "matches." if same else "DIFFERS from what this code makes; file left alone.")
    else:
        SPLIT_FILE.write_text(content, encoding="utf-8", newline="\n")
        print("Split saved.")

    development, test = load_development(), load_test(for_final_scores=True)
    everything = development + test
    side = [c.title in test_titles() for c in everything]
    crossing = [s for (a, b), s in shared_wording([c.text for c in everything]).items() if side[a] != side[b]]
    print(f"Development: {len(development)} contracts\nTest:        {len(test)} contracts "
          f"({len(test) / len(everything):.0%})")
    print(f"Most wording shared across the two sides: {max(crossing):.0%}\n")
    print(f"{'Contracts containing each type':<38}{'dev':>5}{'test':>6}")
    for name in sorted(everything[0].clauses, key=lambda n: -sum(bool(c.clauses[n]) for c in everything)):
        counts = [sum(bool(c.clauses[name]) for c in part) for part in (development, test)]
        print(f"  {name:<36}{counts[0]:>5}{counts[1]:>6}{'   few' if counts[1] < 10 else ''}")


if __name__ == "__main__":
    main()
