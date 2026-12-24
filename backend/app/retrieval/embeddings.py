"""Turn text into numbers that place similar meanings close together."""

from pathlib import Path

MODEL = "Snowflake/snowflake-arctic-embed-xs"
REVISION = "d8c8652110"
MODEL_FILE = "onnx/model_int8.onnx"
MODEL_DIR = Path(__file__).resolve().parents[3] / "data" / "models" / MODEL.replace("/", "--")

DIMENSIONS = 384
MAX_TOKENS = 512
# The model was trained with this in front of questions, but not of passages.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


def download() -> None:
    from huggingface_hub import hf_hub_download

    for name in ("tokenizer.json", MODEL_FILE):
        if not (MODEL_DIR / name).exists():
            hf_hub_download(MODEL, name, revision=REVISION, local_dir=MODEL_DIR)


class Embedder:
    def __init__(self, threads: int = 1):
        import onnxruntime as ort
        from tokenizers import Tokenizer, Truncation

        download()
        tokenizer = Tokenizer.from_file(MODEL_DIR / "tokenizer.json")
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
        tokenizer.padding = None
        self._tokenizer = tokenizer.compile()
        self._token_counts: dict[str, int] = {}

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.enable_cpu_mem_arena = False  # keeps memory low, see evaluation/results/memory.md
        self._session = ort.InferenceSession(
            str(MODEL_DIR / MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )

    def embed_question(self, question: str) -> list[float]:
        return self._embed(QUESTION_PREFIX + question)

    def embed_passage(self, passage: str) -> list[float]:
        return self._embed(passage)

    def _embed(self, text: str) -> list[float]:
        """One text at a time: batches used far more memory and were no faster."""
        import numpy as np

        encoded = self._tokenizer.encode(text)
        inputs = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
        }
        first_token = self._session.run(None, inputs)[0][0][0]  # stands for the whole text
        return (first_token / np.linalg.norm(first_token)).tolist()

    def count_tokens(self, words: list[str]) -> list[int]:
        """How many tokens each word uses, for the chunker."""
        new = list({w for w in words if w not in self._token_counts})
        if new:
            encoded = self._tokenizer.encode_batch(new, add_special_tokens=False, truncation=None)
            self._token_counts.update((w, len(e.ids)) for w, e in zip(new, encoded))
        return [self._token_counts[w] for w in words]
