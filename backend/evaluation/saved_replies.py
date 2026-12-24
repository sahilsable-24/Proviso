"""Ask the language model, but never pay twice for the same request."""

import hashlib
import json
import time
from pathlib import Path

from app.generation import llm

FILE = Path(__file__).resolve().parents[2] / "data" / "llm_replies.jsonl"
TOKENS_PER_MINUTE = 8_000  # Groq free plan for this model
LONGEST_WAIT = 120  # seconds; a longer wait means the daily limit is used up


class DailyLimitReached(Exception):
    pass


class SavedReplies:
    def __init__(self, file: Path = FILE, ask=llm.ask_model, sleep=time.sleep):
        self.file, self.ask, self.sleep = file, ask, sleep
        self.requests = 0
        self.replies = {}
        if file.exists():
            for line in file.read_text(encoding="utf-8").splitlines():
                saved = json.loads(line)
                self.replies[saved["key"]] = llm.Reply(saved["data"], saved["tokens"])

    def __call__(self, instructions: str, message: str, schema: dict) -> llm.Reply:
        # Anything that could change the reply is part of the key.
        request = [llm.MODEL, llm.MAX_OUTPUT_TOKENS, instructions, message, schema]
        key = hashlib.sha256(json.dumps(request).encode()).hexdigest()
        if key not in self.replies:
            reply = self._ask_patiently(instructions, message, schema)
            self.replies[key] = reply
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with self.file.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps({"key": key, "data": reply.data, "tokens": reply.tokens}) + "\n")
            self.sleep(reply.tokens / TOKENS_PER_MINUTE * 60)  # stay under the limit
        return self.replies[key]

    def _ask_patiently(self, instructions, message, schema) -> llm.Reply:
        from groq import RateLimitError

        while True:
            try:
                self.requests += 1
                return self.ask(instructions, message, schema)
            except RateLimitError as error:
                wait = float(error.response.headers.get("retry-after", 60))
                if wait > LONGEST_WAIT:
                    raise DailyLimitReached(f"try again in {wait / 60:.0f} minutes") from error
                self.sleep(wait + 1)
