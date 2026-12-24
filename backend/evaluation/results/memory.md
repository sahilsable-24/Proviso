# Model memory and speed, 24 December 2026

snowflake-arctic-embed-xs + ms-marco-MiniLM-L-6-v2, both int8, one text at a
time, 8 texts each filled to 512 tokens. One run per machine.

| | Laptop (Windows) | Render free (Linux) |
|---|---|---|
| App only | 46 MB | 45 MB |
| App + both models loaded | 144 MB | 161 MB |
| Peak | 186 MB | 281 MB |
| Embed one text, processor time | 129 ms | 139 ms |
| Embed one text, actual wait | 131 ms | 937 ms |
| Rerank one pair, processor time | 143 ms | 146 ms |
| Rerank one pair, actual wait | 143 ms | 989 ms |

Render limits read from the server: 512 MB memory, 0.15 CPU. Peak for the
whole container was 344 MB, which also counts a second copy of the web app and
the model download.

Not measured: shorter texts, several users at once, answer quality.
