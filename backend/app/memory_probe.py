"""TEMPORARY: run the model memory test on Render. Remove once we have the numbers.

The first request starts the test; later requests return its status or result.
Without MEMORY_TEST_KEY set on the server, the endpoint answers 404.
"""

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException

EMBEDDER, RERANKER = "arctic-xs", "minilm-l6"
CGROUP = Path("/sys/fs/cgroup")

router = APIRouter()
state: dict = {"status": "not started"}
lock = threading.Lock()


def run_step(*args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "evaluation.memory_test", *args],
        capture_output=True, text=True, timeout=900,
    )
    if done.returncode:
        # A negative code means the process was killed, e.g. -9 for out of memory.
        raise RuntimeError(f"exit code {done.returncode}: {done.stderr[-500:]}")
    return done.stdout


def run_test() -> None:
    start = time.perf_counter()
    try:
        state["status"] = "downloading models"
        run_step("download", EMBEDDER, RERANKER)
        state["status"] = "measuring"
        measured = time.perf_counter()
        output = run_step(EMBEDDER, RERANKER, "1")
        state["result"] = json.loads(output.splitlines()[-1])
        state["measure_seconds"] = round(time.perf_counter() - measured, 1)
        # Limits the server really gives us, where Linux exposes them.
        for name in ("memory.max", "memory.peak", "cpu.max"):
            file = CGROUP / name
            state[name] = file.read_text().strip() if file.exists() else None
        state["status"] = "done"
    except Exception as error:
        state.update(status="failed", error=str(error))
    state["total_seconds"] = round(time.perf_counter() - start, 1)


@router.get("/memory-test", include_in_schema=False)
def memory_test(x_test_key: str = Header(default="")) -> dict:
    expected = os.environ.get("MEMORY_TEST_KEY", "")
    if not expected or not secrets.compare_digest(x_test_key.encode(), expected.encode()):
        raise HTTPException(status_code=404)
    with lock:
        if state["status"] == "not started":
            state["status"] = "starting"
            threading.Thread(target=run_test, daemon=True).start()
    return state
