"""Pipeline logic with the embedding model, vector store, reranker and LLM replaced by fakes."""
from rag import pipeline, reranker

HITS = [
    {"text": "Operating temperature 0 to 35 C", "source": "intel.pdf", "page": 74, "score": 0.66},
    {"text": "Range 0.2 m to over 3 m", "source": "intel.pdf", "page": 16, "score": 0.61},
    {"text": "RealSense D415 camera", "source": "skuba.pdf", "page": 6, "score": 0.57},
]

class FakeStore:
    def __init__(self):
        self.k = None

    def search(self, qvec, k):
        self.k = k
        return [dict(h) for h in HITS[:k]]

def fake_env(monkeypatch):
    store, prompts = FakeStore(), []
    monkeypatch.setattr(pipeline, "embed", lambda texts: [[0.0, 1.0] for _ in texts])
    monkeypatch.setattr(pipeline, "get_store", lambda: store)
    monkeypatch.setattr(pipeline, "generate", lambda system, user: prompts.append((system, user)) or "0–35 °C")
    return store, prompts

def test_ask_builds_cited_context(monkeypatch):
    store, prompts = fake_env(monkeypatch)
    out = pipeline.ask("D435 operating temperature?", k=2, use_rerank=False)
    assert store.k == 2
    assert out["answer"] == "0–35 °C"
    assert [(s["source"], s["page"], s["rerank_score"]) for s in out["sources"]] == [
        ("intel.pdf", 74, None), ("intel.pdf", 16, None)]
    system, user = prompts[0]
    assert system == pipeline.SYSTEM
    assert "[intel.pdf p.74]\nOperating temperature 0 to 35 C" in user
    assert user.endswith("QUESTION: D435 operating temperature?")
    assert set(out["latency"]) == {"retrieve_s", "generate_s"}

def test_rerank_fetches_candidates_and_reorders(monkeypatch):
    store, _ = fake_env(monkeypatch)
    seen = []

    class FakeCrossEncoder:
        def predict(self, pairs, batch_size):
            seen.extend(pairs)
            return [0.1 if "intel" in p.lower() else 0.9 for _, p in pairs]

    monkeypatch.setattr(reranker, "_model", lambda: FakeCrossEncoder())
    monkeypatch.setattr(reranker, "RERANK_WITH_TITLE", True)
    monkeypatch.setattr(reranker, "doc_title", lambda source: f"TITLE {source}")
    monkeypatch.setattr(pipeline, "RERANK_CANDIDATES", 3)

    hits = pipeline.retrieve("Which camera does the robot use?", k=1, use_rerank=True)
    assert store.k == 3                                   # candidates, not k
    assert [(h["source"], h["rerank_score"]) for h in hits] == [("skuba.pdf", 0.9)]
    assert seen[2] == ("Which camera does the robot use?", "TITLE skuba.pdf\nRealSense D415 camera")

def test_rerank_empty():
    assert reranker.rerank("q", [], 5) == []
