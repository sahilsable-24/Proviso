import pytest
from fastapi.testclient import TestClient

from app import memory_probe
from app.main import app

client = TestClient(app)


@pytest.fixture
def runs(monkeypatch):
    """Replace the real test with a counter, and start from a clean state."""
    calls = []
    monkeypatch.setattr(memory_probe, "run_test", lambda: calls.append(1))
    monkeypatch.setattr(memory_probe, "state", {"status": "not started"})
    return calls


@pytest.mark.parametrize(("server_key", "sent_key"), [("", ""), ("", "x"), ("right", ""), ("right", "wrong")])
def test_hidden_without_the_right_key(monkeypatch, runs, server_key, sent_key):
    monkeypatch.setenv("MEMORY_TEST_KEY", server_key)
    response = client.get("/memory-test", headers={"X-Test-Key": sent_key})
    assert response.status_code == 404
    assert runs == []


def test_right_key_starts_the_test_only_once(monkeypatch, runs):
    monkeypatch.setenv("MEMORY_TEST_KEY", "right")
    for _ in range(3):
        response = client.get("/memory-test", headers={"X-Test-Key": "right"})
        assert response.status_code == 200
    assert runs == [1]
