"""Measure how much memory the embedding model and reranker need.

Run from backend/:  uv run --group models python -m evaluation.memory_test

Each combination runs in its own process, on worst-case input (every text
filled to the 512-token limit), so readings do not affect each other.
This measures memory and speed only, not how good the models are.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

RENDER_LIMIT_MB = 512
# Room is left for what is not measured here: database driver, LangGraph,
# PDF parsing and several users at once.
FITS_SHARE = 0.5
RISKY_SHARE = 0.8
MAX_TOKENS = 512
ITEMS = 8  # chunks to embed, and question-clause pairs to rerank
MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models"

# name: (Hugging Face repo, pinned version, int8 file)
EMBEDDERS = {
    "bge-small": ("Xenova/bge-small-en-v1.5", "ea104dacec", "onnx/model_int8.onnx"),
    "arctic-xs": ("Snowflake/snowflake-arctic-embed-xs", "d8c8652110", "onnx/model_int8.onnx"),
}
RERANKERS = {
    "minilm-l6": ("Xenova/ms-marco-MiniLM-L-6-v2", "a09144355a", "onnx/model_int8.onnx"),
    "jina-tiny": ("jinaai/jina-reranker-v1-tiny-en", "aca45de694", "onnx/model_int8.onnx"),
    "mxbai-xsmall": ("mixedbread-ai/mxbai-rerank-xsmall-v1", "b5c6e9da73", "onnx/model_quantized.onnx"),
}

QUESTION = "Can the supplier end the agreement early?"
CLAUSE = "Either party may terminate this Agreement on thirty days written notice. "


def verdict(peak_mb: float) -> str:
    """Say whether a peak reading is safe on Render: "fits", "risky" or "too big"."""
    share = peak_mb / RENDER_LIMIT_MB
    if share <= FITS_SHARE:
        return "fits"
    if share <= RISKY_SHARE:
        return "risky"
    return "too big"


def memory_mb() -> tuple[float, float]:
    """Return (current, peak) memory of this process in MB."""
    import psutil

    info = psutil.Process().memory_info()
    if sys.platform == "win32":
        peak = info.peak_wset
    else:
        status = Path("/proc/self/status").read_text()
        peak = int(status.split("VmHWM:")[1].split()[0]) * 1024
    return info.rss / 2**20, peak / 2**20


class Model:
    def __init__(self, repo: str, revision: str, file: str):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        folder = MODEL_DIR / repo.replace("/", "--")
        tokenizer = Tokenizer.from_file(folder / "tokenizer.json")
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
        tokenizer.padding = Padding()
        self.tokenizer = tokenizer.compile()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # Render free has 0.1 CPU
        options.enable_cpu_mem_arena = False  # hand memory back after each run
        self.session = ort.InferenceSession(
            str(folder / file), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def run(self, texts: list, batch_size: int):
        import numpy as np

        outputs = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(texts[start : start + batch_size])
            inputs = {
                "input_ids": np.array([e.ids for e in batch], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in batch], dtype=np.int64),
            }
            inputs = {k: v for k, v in inputs.items() if k in self.input_names}
            outputs.append(self.session.run(None, inputs)[0])
        return outputs


def measure(embedder: str, reranker: str, batch_size: int) -> dict:
    """Load the chosen models beside the real app, use them, and report memory."""
    import app.main  # noqa: F401  the web app must fit in the same memory

    result = {"app_only_mb": memory_mb()[0]}
    embed = Model(*EMBEDDERS[embedder]) if embedder != "-" else None
    rerank = Model(*RERANKERS[reranker]) if reranker != "-" else None
    result["loaded_mb"] = memory_mb()[0]

    long_text = CLAUSE * 60
    if embed:
        cpu, wall = time.process_time(), time.perf_counter()
        embed.run([long_text] * ITEMS, batch_size)
        result["embed_ms"] = (time.process_time() - cpu) / ITEMS * 1000
        result["embed_wait_ms"] = (time.perf_counter() - wall) / ITEMS * 1000
    if rerank:
        cpu, wall = time.process_time(), time.perf_counter()
        rerank.run([(QUESTION, long_text)] * ITEMS, batch_size)
        result["rerank_ms"] = (time.process_time() - cpu) / ITEMS * 1000
        result["rerank_wait_ms"] = (time.perf_counter() - wall) / ITEMS * 1000

    result["settled_mb"], result["peak_mb"] = memory_mb()
    return result


def download_models(names: list[str]) -> None:
    from huggingface_hub import hf_hub_download

    models = EMBEDDERS | RERANKERS
    for repo, revision, file in (models[name] for name in names):
        for name in ("tokenizer.json", file):
            hf_hub_download(
                repo, name, revision=revision, local_dir=MODEL_DIR / repo.replace("/", "--")
            )


def main() -> None:
    download_models([*EMBEDDERS, *RERANKERS])
    runs = [("-", "-", 1)]
    runs += [(e, "-", 1) for e in EMBEDDERS]
    runs += [("-", r, 1) for r in RERANKERS]
    runs += [(e, r, b) for e in EMBEDDERS for r in RERANKERS for b in (1, 8)]

    print(f"Render limit: {RENDER_LIMIT_MB} MB. ms = processor time per 512-token item.\n")
    print(f"{'embedder':<11}{'reranker':<14}{'batch':>5}{'loaded':>8}{'settled':>9}"
          f"{'peak MB':>9}{'embed ms':>10}{'rerank ms':>11}  verdict")
    for embedder, reranker, batch in runs:
        done = subprocess.run(
            [sys.executable, "-m", "evaluation.memory_test", embedder, reranker, str(batch)],
            capture_output=True, text=True,
        )
        if done.returncode:
            print(f"{embedder:<11}{reranker:<14}{batch:>5}  FAILED: {done.stderr.strip()[-300:]}")
            continue
        r = json.loads(done.stdout.splitlines()[-1])
        print(f"{embedder:<11}{reranker:<14}{batch:>5}{r['loaded_mb']:>8.0f}{r['settled_mb']:>9.0f}"
              f"{r['peak_mb']:>9.0f}{r.get('embed_ms', 0):>10.0f}{r.get('rerank_ms', 0):>11.0f}"
              f"  {verdict(r['peak_mb'])}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["download"]:
        download_models(sys.argv[2:])
    elif len(sys.argv) == 4:
        print(json.dumps(measure(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
    else:
        main()
