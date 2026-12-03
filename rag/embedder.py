from functools import lru_cache
from .config import EMBED_MODEL

@lru_cache
def _model():
    # Imported here so modules that only need the pipeline's logic (and the tests) don't load torch.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)

def embed(texts: list[str]) -> list[list[float]]:
    # Unit-length vectors: cosine similarity and dot product give the same ranking.
    return _model().encode(texts, normalize_embeddings=True,
                           batch_size=16, show_progress_bar=len(texts) > 50).tolist()
