"""How often does chunking slice through a clause that a lawyer marked?

Run from backend/:  uv run --group models python -m evaluation.chunking_report

Uses development contracts only. Compares cutting by clause with the simple
baseline of cutting every N tokens.
"""

from bisect import bisect_right
from itertools import accumulate
from statistics import mean

from app.ingestion.chunking import WORD, Chunk, chunk_by_clause
from evaluation.datasets.split import load_development
from evaluation.memory_test import EMBEDDERS, MODEL_DIR, download_models

SIZES = (256, 384, 510)  # the models read 512, including two special tokens
LONG_MARK_WORDS = 20  # shorter marks, such as names and dates, are rarely cut


def token_counter():
    from tokenizers import Tokenizer

    download_models(["arctic-xs"])
    folder = MODEL_DIR / EMBEDDERS["arctic-xs"][0].replace("/", "--")
    tokenizer = Tokenizer.from_file(folder / "tokenizer.json")
    tokenizer.truncation = tokenizer.padding = None
    compiled = tokenizer.compile()
    known: dict[str, int] = {}

    def count(words: list[str]) -> list[int]:
        new = list({w for w in words if w not in known})
        encoded = compiled.encode_batch(new, add_special_tokens=False) if new else []
        known.update((w, len(e.ids)) for w, e in zip(new, encoded))
        return [known[w] for w in words]

    return count


def chunk_fixed(text: str, count_tokens, max_tokens: int) -> list[Chunk]:
    words = list(WORD.finditer(text))
    tokens = [0, *accumulate(count_tokens([w.group() for w in words]))]
    chunks, start = [], 0
    while start < len(words):
        end = max(bisect_right(tokens, tokens[start] + max_tokens) - 1, start + 1)
        a, b = words[start].start(), words[end - 1].end()
        chunks.append(Chunk(a, b, text[a:b]))
        start = end
    return chunks


def is_whole(start: int, end: int, chunks: list[Chunk], starts: list[int]) -> bool:
    """True if one chunk contains the mark from start to end."""
    position = bisect_right(starts, start) - 1
    return position >= 0 and end <= chunks[position].end


def main() -> None:
    contracts = load_development()
    count = token_counter()
    print(f"{len(contracts)} development contracts\n")
    print(f"{'limit':>5}  {'method':<10}{'chunks':>8}{'avg tokens':>12}{'marks cut':>11}{'long marks cut':>16}")
    for size in SIZES:
        for name, method in (("fixed", chunk_fixed), ("by clause", chunk_by_clause)):
            total, tokens, cut, cut_long = 0, [], [], []
            for contract in contracts:
                chunks = method(contract.text, count, size)
                starts = [c.start for c in chunks]
                total += len(chunks)
                tokens += [sum(count(WORD.findall(c.text))) for c in chunks]
                for span in {s for spans in contract.clauses.values() for s in spans}:
                    end = span.start + len(span.text.rstrip())
                    missed = not is_whole(span.start, end, chunks, starts)
                    cut.append(missed)
                    if len(span.text.split()) >= LONG_MARK_WORDS:
                        cut_long.append(missed)
            assert max(tokens) <= size
            print(f"{size:>5}  {name:<10}{total:>8}{mean(tokens):>12.0f}{mean(cut):>11.1%}{mean(cut_long):>16.1%}",
                  flush=True)
    print(f"\n{len(cut)} marks, {len(cut_long)} of them long ({LONG_MARK_WORDS}+ words)")


if __name__ == "__main__":
    main()
