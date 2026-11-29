import os
from dotenv import load_dotenv
load_dotenv()

VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")
LLM_BACKEND    = os.getenv("LLM_BACKEND", "ollama")
EMBED_MODEL    = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
MONGODB_URI    = os.getenv("MONGODB_URI")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TOP_K = 5

# Reranker: ดึงผู้สมัคร RERANK_CANDIDATES อันด้วย embedding แล้วให้ reranker คัดเหลือ TOP_K
USE_RERANK        = os.getenv("USE_RERANK", "1") == "1"
RERANK_MODEL      = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))   # token สูงสุดของ คำถาม+chunk
RERANK_WITH_TITLE = os.getenv("RERANK_WITH_TITLE", "1") == "1"   # ใส่ชื่อเอกสาร (data/titles.json) หน้า chunk