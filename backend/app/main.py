"""FastAPI entry point."""

from fastapi import FastAPI

app = FastAPI(title="Proviso API")


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the web process is up.

    Pinged every 10 minutes to keep the free server awake, so it must not
    touch the database or any other outside service.
    """
    return {"status": "ok"}
