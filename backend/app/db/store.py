"""Save contracts and find their closest chunks by meaning."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg

from app.ingestion.chunking import Chunk

SCHEMA = Path(__file__).with_name("schema.sql")


@dataclass(frozen=True)
class Match:
    contract_id: int
    start: int
    end: int
    text: str
    similarity: float  # 1.0 means the same direction, so the closest meaning


def connect() -> psycopg.Connection:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set; see .env.example")
    return psycopg.connect(url, connect_timeout=30)  # a sleeping database needs a moment


def create_tables(connection: psycopg.Connection) -> None:
    connection.execute(SCHEMA.read_text(encoding="utf-8"))


def to_vector(numbers: Sequence[float]) -> str:
    """Write an embedding the way pgvector reads it."""
    return "[" + ",".join(f"{n:.7g}" for n in numbers) + "]"


def save_contract(
    connection: psycopg.Connection,
    source: str,
    title: str,
    text: str,
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Save a contract with all its chunks, or nothing at all if something fails."""
    with connection.transaction():
        contract_id = connection.execute(
            "INSERT INTO contracts (source, title, text) VALUES (%s, %s, %s) RETURNING id",
            (source, title, text),
        ).fetchone()[0]
        with connection.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO chunks (contract_id, position, start_char, end_char, text, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s::vector)""",
                [
                    (contract_id, position, chunk.start, chunk.end, chunk.text, to_vector(embedding))
                    for position, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                ],
            )
    return contract_id


def saved_titles(connection: psycopg.Connection, source: str) -> set[str]:
    rows = connection.execute("SELECT title FROM contracts WHERE source = %s", (source,))
    return {title for (title,) in rows}


def closest_chunks(
    connection: psycopg.Connection, contract_id: int, embedding: Sequence[float], limit: int = 5
) -> list[Match]:
    """The chunks of one contract whose meaning is closest to the embedding."""
    rows = connection.execute(
        """SELECT contract_id, start_char, end_char, text, 1 - (embedding <=> %(v)s::vector)
           FROM chunks WHERE contract_id = %(id)s
           ORDER BY embedding <=> %(v)s::vector LIMIT %(limit)s""",
        {"v": to_vector(embedding), "id": contract_id, "limit": limit},
    )
    return [Match(*row) for row in rows]
