"""Cut a contract into chunks that follow its clauses.

Every chunk is an exact slice of the contract, text[start:end], so the app can
highlight it in the document.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate, pairwise

# Takes a list of words and returns how many model tokens each one uses.
CountTokens = Callable[[list[str]], list[int]]

MAX_TOKENS = 384
MIN_TOKENS = 64  # smaller clauses, such as a bare heading, join the next one

# Very long "words" are signature lines and dotted leaders; cut them up.
WORD = re.compile(r"\S{1,50}")

# "12.3 Termination", "4. Term", "ARTICLE IV", "Section 5. Fees": at the start of
# a line, or after the end of a sentence for contracts typed as one long paragraph.
CLAUSE = re.compile(
    r"""(?: ^[ ]* | (?<=[.;:])\s+ )
        (?P<start>
            (?: \d{1,2}\.\s* | \d{1,2}(?:\.\d{1,2})+\.?\s+ ) (?=["“']?[A-Z])
          | (?: ARTICLE | Article ) \s+ (?: \d+ | [IVXL]+ ) \b (?! \s+ (?:of|and|or|shall)\b )
          | (?: SECTION | Section ) \s+ \d+(?:\.\d+)* \.? \s+ (?=["“']?[A-Z])
        )""",
    re.MULTILINE | re.VERBOSE,
)

# Where to cut a clause that is too long, best place first.
WITHIN_CLAUSE = [
    re.compile(r"^[ ]*(?P<start>\(\w{1,4}\)\s)", re.MULTILINE),  # sub-item: (a), (iv), (2)
    re.compile(r"\n[^\S\n]*\n\s*(?P<start>\S)"),  # paragraph
    re.compile(r"[.;:][\"”')]?\s+(?P<start>[A-Z(\"“])"),  # sentence
]


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    text: str


def chunk_by_clause(
    text: str,
    count_tokens: CountTokens,
    max_tokens: int = MAX_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> list[Chunk]:
    # Uploaded files are untrusted: a long run of blank lines at the end would make
    # the patterns below extremely slow. Positions are unaffected.
    text = text.rstrip()
    words = list(WORD.finditer(text))
    if not words:
        return []
    word_starts = [w.start() for w in words]
    # tokens[b] - tokens[a] is the size of words a up to b.
    tokens = [0, *accumulate(count_tokens([w.group() for w in words]))]

    def cut_points(pattern: re.Pattern) -> list[int]:
        return sorted({bisect_left(word_starts, m.start("start")) for m in pattern.finditer(text)})

    clause_cuts = sorted({0, *cut_points(CLAUSE), len(words)})
    inner_cuts = [cut_points(pattern) for pattern in WITHIN_CLAUSE]

    pieces = []
    for start, end in _join_small(list(pairwise(clause_cuts)), tokens, min_tokens, max_tokens):
        pieces += _split_large(start, end, tokens, inner_cuts, max_tokens)
    return [
        Chunk(words[a].start(), words[b - 1].end(), text[words[a].start() : words[b - 1].end()])
        for a, b in pieces
    ]


def _join_small(pieces, tokens, min_tokens, max_tokens):
    """Join each too-small piece to the next one if the result fits.

    Also join if the next one is oversized: it will be cut anyway, and this keeps
    a heading with the start of its clause.
    """
    joined = []
    for start, end in pieces:
        if joined:
            previous = joined[-1]
            small = tokens[previous[1]] - tokens[previous[0]] < min_tokens
            fits = tokens[end] - tokens[previous[0]] <= max_tokens
            oversized = tokens[end] - tokens[start] > max_tokens
            if small and (fits or oversized):
                joined[-1] = (previous[0], end)
                continue
        joined.append((start, end))
    return joined


def _split_large(start, end, tokens, inner_cuts, max_tokens):
    """Cut an oversized piece at the best place in the second half of each window."""
    pieces = []
    while tokens[end] - tokens[start] > max_tokens:
        # The furthest word we may cut at, always moving forward by at least one word.
        furthest = max(bisect_right(tokens, tokens[start] + max_tokens) - 1, start + 1)
        halfway = bisect_left(tokens, tokens[start] + max_tokens / 2)
        cut = furthest
        for cuts in inner_cuts:
            position = bisect_right(cuts, furthest) - 1
            if position >= 0 and cuts[position] >= max(halfway, start + 1):
                cut = cuts[position]
                break
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces
