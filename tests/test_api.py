"""API tests with rag.pipeline replaced by a stub, so no model or database is loaded."""
import sys
import types

import pytest
from fastapi.testclient import TestClient

calls = []
stub = types.ModuleType("rag.pipeline")
stub.ask = lambda question, k: calls.append((question, k)) or {"answer": "ok", "sources": [], "contexts": [],
                                                                 "latency": {"retrieve_s": 0, "generate_s": 0}}
stub.ingest = lambda: 431

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(sys.modules, "rag.pipeline", stub)
    monkeypatch.delitem(sys.modules, "app.api", raising=False)
    from app import api
    calls.clear()
    return TestClient(api.app), api

def test_health(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}

def test_ask_strips_question_and_uses_default_k(client):
    c, api = client
    r = c.post("/ask", json={"question": "  กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร  "})
    assert r.status_code == 200 and r.json()["answer"] == "ok"
    assert calls == [("กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร", api.config.TOP_K)]

@pytest.mark.parametrize("body", [{"question": "   "}, {"question": "q", "k": 0}, {"question": "q", "k": 21}, {}])
def test_ask_rejects_invalid_input(client, body):
    c, _ = client
    assert c.post("/ask", json=body).status_code == 422
    assert calls == []

def test_ingest_disabled_without_api_key(client, monkeypatch):
    c, api = client
    monkeypatch.setattr(api.config, "API_KEY", None)
    assert c.post("/ingest", headers={"X-API-Key": "anything"}).status_code == 403

def test_ingest_requires_matching_key(client, monkeypatch):
    c, api = client
    monkeypatch.setattr(api.config, "API_KEY", "secret")
    assert c.post("/ingest").status_code == 401
    assert c.post("/ingest", headers={"X-API-Key": "wrong"}).status_code == 401
    r = c.post("/ingest", headers={"X-API-Key": "secret"})
    assert r.status_code == 200 and r.json() == {"status": "done", "chunks": 431}
