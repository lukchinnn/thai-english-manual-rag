from functools import lru_cache
from .config import RERANK_MODEL, RERANK_MAX_LENGTH, RERANK_WITH_TITLE
from .loader import doc_title

@lru_cache
def _model():
    import torch
    from sentence_transformers import CrossEncoder
    # bge-m3 + reranker + LLM in fp32 do not fit in 8 GB of VRAM, so use fp16 on the GPU.
    kwargs = {"dtype": torch.float16} if torch.cuda.is_available() else {}
    return CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LENGTH, model_kwargs=kwargs)

def rerank(question: str, hits: list[dict], top_k: int) -> list[dict]:
    """Score each (question, chunk) pair together and keep the top_k chunks.
    Adds hit["rerank_score"] (0–1); the embedding score stays in hit["score"]."""
    if not hits:
        return []
    def passage(h):
        # Prefix the document description so the reranker knows that, for example,
        # "RealSense D415" on this page is the robot's camera, not a datasheet entry.
        return f"{doc_title(h['source'])}\n{h['text']}" if RERANK_WITH_TITLE else h["text"]
    scores = _model().predict([(question, passage(h)) for h in hits], batch_size=8)
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]
