from functools import lru_cache
from sentence_transformers import CrossEncoder
from .config import RERANK_MODEL, RERANK_MAX_LENGTH, RERANK_WITH_TITLE
from .loader import doc_title

@lru_cache
def _model():
    return CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LENGTH)

def rerank(question: str, hits: list[dict], top_k: int) -> list[dict]:
    """อ่านคำถามคู่กับแต่ละ chunk แล้วเรียงใหม่ตาม rerank_score (0–1, sigmoid)
    คะแนน embedding เดิมยังอยู่ใน hit["score"]"""
    if not hits:
        return []
    def passage(h):
        # ใส่ชื่อเอกสารไว้หน้า chunk ให้ reranker รู้ว่า "RealSense D415" นี้อยู่ในคู่มือหุ่นยนต์
        return f"{doc_title(h['source'])}\n{h['text']}" if RERANK_WITH_TITLE else h["text"]
    scores = _model().predict([(question, passage(h)) for h in hits], batch_size=8)
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]
