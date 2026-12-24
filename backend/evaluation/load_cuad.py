"""Chunk, embed and save CUAD development contracts in the database.

Run from backend/:
    uv run --env-file ../.env --group models python -m evaluation.load_cuad --limit 5

Contracts already saved are skipped, so it can be stopped and run again.
The held-out test contracts are never loaded here.
"""

import argparse
import os
import sys
import time

from app.db.store import closest_chunks, connect, create_tables, save_contract, saved_titles
from app.ingestion.chunking import chunk_by_clause
from app.retrieval.embeddings import Embedder
from evaluation.datasets.split import load_development

SOURCE = "cuad-development"
SAMPLE_QUESTION = "Which country or state's law governs this contract?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="load at most this many contracts in total")
    limit = parser.parse_args().limit
    # Windows cannot print every character found in contracts; show "?" instead of stopping.
    sys.stdout.reconfigure(errors="replace")

    embedder = Embedder(threads=max(1, (os.cpu_count() or 2) // 2))
    with connect() as connection:
        create_tables(connection)
        connection.commit()
        done = saved_titles(connection, SOURCE)
        connection.commit()
        for contract in load_development()[:limit]:
            if contract.title in done:
                continue
            start = time.perf_counter()
            chunks = chunk_by_clause(contract.text, embedder.count_tokens)
            embeddings = [embedder.embed_passage(chunk.text) for chunk in chunks]
            embedded = time.perf_counter()
            save_contract(connection, SOURCE, contract.title, contract.text, chunks, embeddings)
            connection.commit()
            print(f"{len(chunks):>4} chunks  embed {embedded - start:5.1f}s  "
                  f"save {time.perf_counter() - embedded:4.1f}s  {contract.title[:60]}", flush=True)
        report(connection, embedder)


def report(connection, embedder: Embedder) -> None:
    contracts, chunks, size, wrong = connection.execute(
        """SELECT (SELECT count(*) FROM contracts), count(*),
                  pg_size_pretty(pg_database_size(current_database())),
                  count(*) FILTER (WHERE chunks.text <>
                      substr(contracts.text, start_char + 1, end_char - start_char))
           FROM chunks JOIN contracts ON contracts.id = contract_id"""
    ).fetchone()
    print(f"\nIn the database: {contracts} contracts, {chunks} chunks, {size} in total")
    print(f"Chunks whose saved position is wrong: {wrong}")

    print(f"\nSample question: {SAMPLE_QUESTION}")
    embedding = embedder.embed_question(SAMPLE_QUESTION)
    rows = connection.execute("SELECT id, title FROM contracts ORDER BY id LIMIT 5").fetchall()
    for contract_id, title in rows:
        for match in closest_chunks(connection, contract_id, embedding, limit=1):
            print(f"\n{title[:70]}\n  {match.similarity:.2f}  {' '.join(match.text.split())[:200]}")


if __name__ == "__main__":
    main()
