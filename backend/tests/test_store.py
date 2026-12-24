import os

import pytest

from app.db.store import closest_chunks, connect, create_tables, save_contract, to_vector
from app.ingestion.chunking import Chunk

needs_database = pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="no DATABASE_URL")


def pointing(direction: int) -> list[float]:
    return [1.0 if n == direction else 0.0 for n in range(384)]


@pytest.fixture
def connection():
    """A real database, where nothing the test does is kept."""
    with connect() as connection:
        create_tables(connection)
        yield connection
        connection.rollback()


def test_vector_format():
    assert to_vector([1.0, -0.25, 1e-9]) == "[1,-0.25,1e-09]"


@needs_database
def test_closest_chunk_comes_first_and_other_contracts_stay_out(connection):
    text = "Fees are due. Ohio law applies."
    chunks = [Chunk(0, 13, text[0:13]), Chunk(14, 31, text[14:31])]
    mine = save_contract(connection, "test", "mine", text, chunks, [pointing(0), pointing(1)])
    save_contract(connection, "test", "other", text, chunks, [pointing(0), pointing(1)])

    matches = closest_chunks(connection, mine, pointing(1))

    assert [m.text for m in matches] == ["Ohio law applies.", "Fees are due."]
    assert {m.contract_id for m in matches} == {mine}
    assert text[matches[0].start : matches[0].end] == matches[0].text
    assert matches[0].similarity == pytest.approx(1)


@needs_database
def test_failed_save_leaves_nothing_behind(connection):
    with pytest.raises(ValueError):  # two chunks but one embedding
        save_contract(connection, "test", "broken", "a b", [Chunk(0, 1, "a"), Chunk(2, 3, "b")], [pointing(0)])
    count = connection.execute("SELECT count(*) FROM contracts WHERE source = 'test'").fetchone()[0]
    assert count == 0
