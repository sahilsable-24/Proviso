"""FastAPI entry point."""

from fastapi import FastAPI

from app.memory_probe import router as memory_probe_router

app = FastAPI(title="Proviso API")
app.include_router(memory_probe_router)  # temporary, see app/memory_probe.py


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the web process is up.

    Pinged every 10 minutes to keep the free server awake, so it must not
    touch the database or any other outside service.
    """
    return {"status": "ok"}
