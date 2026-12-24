# Plain RAG answers (baseline)

79 development questions, each about a different contract. Model openai/gpt-oss-120b, top 5 chunks, one request each.

A small sample: the range shows where the true rate probably lies.

## Lawyers marked this clause (40)

| Outcome | Count | Rate | Likely range |
|---|---|---|---|
| cites a marked clause | 25 | 62% | 47% to 76% |
| cites other text | 3 | 8% | 3% to 20% |
| says not found: search missed it | 6 | 15% | 7% to 29% |
| says not found: it was in the passages | 4 | 10% | 4% to 23% |
| rejected: no real quote | 2 | 5% | 1% to 17% |

## Lawyers marked nothing (39)

| Outcome | Count | Rate | Likely range |
|---|---|---|---|
| says not found | 33 | 85% | 70% to 93% |
| gives an answer with a real quote | 5 | 13% | 6% to 27% |
| rejected: no real quote | 1 | 3% | 0% to 13% |

Quotes that are not in the contract: 7 of 55. Average tokens per question: 1525.
