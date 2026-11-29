from fastapi import FastAPI
from pydantic import BaseModel
from rag.pipeline import ask, ingest

app = FastAPI(title="RAG Manuals API")

class Question(BaseModel):
    question: str
    k: int = 5

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest")
def run_ingest():
    ingest()
    return {"status": "done"}

@app.post("/ask")
def run_ask(q: Question):
    return ask(q.question, q.k)