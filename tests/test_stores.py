import pytest

from rag import mongo_store
from rag.mongo_store import MongoStore
from rag.stores import ChromaStore

def test_chroma_score_is_cosine_similarity(tmp_path):
    store = ChromaStore(path=str(tmp_path / "db"))
    chunks = [{"id": "a", "text": "same direction", "source": "x.pdf", "page": 1},
              {"id": "b", "text": "60 degrees off", "source": "x.pdf", "page": 2}]
    store.add(chunks, [[1.0, 0.0], [0.6, 0.8]])
    hits = store.search([1.0, 0.0], k=2)
    assert [h["page"] for h in hits] == [1, 2]
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert hits[1]["score"] == pytest.approx(0.6, abs=1e-5)

class FakeCollection:
    def __init__(self, results):
        self.results, self.pipeline = results, None

    def aggregate(self, pipeline):
        self.pipeline = pipeline
        return iter([dict(r) for r in self.results])

def test_mongo_score_converted_to_cosine():
    # Atlas returns (1 + cos) / 2; 0.812 corresponds to cosine 0.624.
    col = FakeCollection([{"text": "t", "source": "s.pdf", "page": 5, "score": 0.812}])
    hits = MongoStore(collection=col).search([0.1, 0.2], k=3)
    assert hits[0]["score"] == pytest.approx(0.624)
    stage = col.pipeline[0]["$vectorSearch"]
    assert stage["limit"] == 3 and stage["numCandidates"] == 60 and "filter" not in stage

def test_mongo_search_filters_by_source():
    col = FakeCollection([])
    MongoStore(collection=col).search([0.1], k=5, source="manual.pdf")
    assert col.pipeline[0]["$vectorSearch"]["filter"] == {"source": "manual.pdf"}

def test_mongo_requires_uri(monkeypatch):
    monkeypatch.setattr(mongo_store, "MONGODB_URI", None)
    with pytest.raises(RuntimeError, match="MONGODB_URI"):
        MongoStore()
