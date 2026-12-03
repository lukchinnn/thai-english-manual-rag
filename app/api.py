import secrets
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from rag import config
from rag.pipeline import ask, ingest

app = FastAPI(
    title="Thai–English Manual RAG API",
    version="1.0.0",
    description="Ask questions about robot and camera manuals in Thai or English. "
                "Answers come only from the indexed PDFs and cite the source page.",
)

class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)] = Field(
        examples=["กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร"])
    k: int = Field(default=config.TOP_K, ge=1, le=20, description="Number of chunks passed to the LLM")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def run_ask(q: Question):
    return ask(q.question, q.k)

@app.post("/ingest")
def run_ingest(x_api_key: Annotated[str | None, Header()] = None):
    """Re-index every PDF in data/. Requires the X-API-Key header to match API_KEY in .env."""
    if not config.API_KEY:
        raise HTTPException(403, "Re-indexing over HTTP is disabled. Set API_KEY in .env, "
                                 "or run `python -m rag.pipeline` on the server.")
    if not x_api_key or not secrets.compare_digest(x_api_key, config.API_KEY):
        raise HTTPException(401, "Missing or invalid X-API-Key header.")
    return {"status": "done", "chunks": ingest()}
