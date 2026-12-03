import os
from dotenv import load_dotenv

load_dotenv()

VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")   # chroma | mongo
LLM_BACKEND    = os.getenv("LLM_BACKEND", "ollama")      # ollama | gemini
EMBED_MODEL    = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
MONGODB_URI    = os.getenv("MONGODB_URI")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TOP_K          = int(os.getenv("TOP_K", "5"))            # chunks passed to the LLM

# Required for POST /ingest. When unset, re-indexing over HTTP is disabled.
API_KEY = os.getenv("API_KEY")

# Reranker: embedding search returns RERANK_CANDIDATES chunks, the reranker keeps TOP_K.
# Off by default: in eval/ it found more answer pages but did not improve answers with qwen2.5:3b.
USE_RERANK        = os.getenv("USE_RERANK", "0") == "1"
RERANK_MODEL      = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))   # max tokens for question + chunk
RERANK_WITH_TITLE = os.getenv("RERANK_WITH_TITLE", "1") == "1"   # prefix each chunk with its data/titles.json description
