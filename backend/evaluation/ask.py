"""Ask one question about one saved contract. Uses one Groq request.

Run from backend/:
    uv run --env-file ../.env --group models python -m evaluation.ask LOHA "Which law governs?"
"""

import sys

from app.db.store import connect
from app.generation.plain_rag import ask_contract
from app.retrieval.embeddings import Embedder


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python -m evaluation.ask "part of the title" "question"')
    part, question = sys.argv[1:]
    with connect() as connection:
        rows = connection.execute(
            "SELECT id, title FROM contracts WHERE strpos(lower(title), lower(%s)) > 0 ORDER BY title",
            (part,),
        ).fetchall()
        if not rows:
            raise SystemExit(f"No saved contract has {part!r} in its title")
        contract_id, title = rows[0]
        answer = ask_contract(connection, Embedder(), contract_id, question)

    print(f"Contract: {title}\nQuestion: {question}\n")
    print(f"[{answer.status}] {answer.text}\n")
    for citation in answer.citations:
        print(f'  characters {citation.start}-{citation.end}: "{" ".join(citation.text.split())}"')
    for quote in answer.failed_quotes:
        print(f'  NOT IN THE CONTRACT: "{quote}"')
    print(f"\n{len(answer.passages)} passages searched, {answer.tokens} tokens used")


if __name__ == "__main__":
    main()
