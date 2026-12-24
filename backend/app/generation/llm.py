"""The only place that talks to the language model."""

import json
from dataclasses import dataclass

MODEL = "openai/gpt-oss-120b"
MAX_OUTPUT_TOKENS = 1500  # includes the model's hidden reasoning


@dataclass(frozen=True)
class Reply:
    data: dict
    tokens: int


def ask_model(instructions: str, message: str, schema: dict) -> Reply:
    """Get a reply that is guaranteed to match the schema. Needs GROQ_API_KEY."""
    from groq import Groq

    response = Groq(timeout=60).chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": message},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": schema},
        },
        temperature=0,
        reasoning_effort="low",  # saves tokens; the free plan allows 200,000 a day
        max_completion_tokens=MAX_OUTPUT_TOKENS,
    )
    return Reply(json.loads(response.choices[0].message.content), response.usage.total_tokens)
