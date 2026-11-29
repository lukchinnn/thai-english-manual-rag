# Thai–English Manual RAG

Ask questions about technical manuals in **Thai or English** and get answers that cite the source file and page. The manuals can be in English while the question is in Thai.

Retrieval uses the multilingual [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) embedding model, so a Thai question such as "กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร" finds the English passage about operating temperature.

## How it works

```
PDF ──► chunk (800 chars, 150 overlap) ──► bge-m3 embeddings ──► Chroma / MongoDB Atlas
                                                                        │
question ──► bge-m3 embedding ──► top-k cosine search ──────────────────┘
                                         │
                                         ▼
                     LLM (Ollama qwen2.5 / Gemini) answers from the context only
                     and replies "ไม่พบข้อมูลในเอกสาร" when the context has no answer
```

| Part | File | Options |
|---|---|---|
| PDF loading and chunking | `rag/loader.py` | — |
| Embeddings | `rag/embedder.py` | `EMBED_MODEL` |
| Vector store | `rag/stores.py`, `rag/mongo_store.py` | `VECTOR_BACKEND=chroma \| mongo` |
| LLM | `rag/llm.py` | `LLM_BACKEND=ollama \| gemini` |
| Pipeline (`ingest`, `retrieve`, `ask`) | `rag/pipeline.py` | — |
| REST API | `app/api.py` | — |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Local LLM (default backend)
ollama pull qwen2.5:3b
```

Create a `.env` file:

```env
VECTOR_BACKEND=chroma        # chroma | mongo
LLM_BACKEND=ollama           # ollama | gemini
EMBED_MODEL=BAAI/bge-m3
OLLAMA_MODEL=qwen2.5:3b
# MONGODB_URI=mongodb+srv://...   # only for VECTOR_BACKEND=mongo
# GEMINI_API_KEY=...              # only for LLM_BACKEND=gemini
```

Put your PDF manuals in `data/`. The PDFs must contain text; scanned PDFs need OCR first, for example `ocrmypdf -l tha+eng`.

## Usage

### 1. Build the index

```bash
python -m rag.pipeline
```

The first run downloads bge-m3 (about 2.3 GB).

### 2. Run the API

```bash
uvicorn app.api:app --reload
```

Open the interactive docs at http://127.0.0.1:8000/docs:

![RAG Manuals API docs](docs/images/api-docs.png)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | Re-index every PDF in `data/` |
| `POST` | `/ask` | Ask a question: `{"question": "...", "k": 5}` |

Example:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร"}'
```

The response contains `answer`, `sources` (file, page, score), `contexts` (the retrieved text) and `latency` (retrieval and generation time in seconds).

### 3. Quick tests

```bash
python -m scripts.smoke_test   # check chunking and Thai–English embedding similarity
python -m scripts.ask_test     # three answer cases
```

Results of `ask_test` on the Intel RealSense D400 datasheet with `qwen2.5:3b`:

| Case | Question | Top score | Result |
|---|---|---|---|
| Answer in the document | What is the depth range of the D435 camera? | 0.683 | 0.3 m to over 4 m, cited [p.16] ✅ |
| Thai question, English document | กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร | 0.660 | 0 °C to 35 °C (correct, but no citation) ⚠️ |
| Unrelated question | ใครเป็นนายกฯ | 0.414 | "ไม่พบข้อมูลในเอกสาร" ✅ |

The 3B model sometimes leaves out the citation when it also has to translate. A larger model such as `qwen2.5:7b` follows the citation rule more reliably.

## Project structure

```
app/        FastAPI app (api.py) and UI (ui.py)
data/       PDF manuals (not committed)
docs/       Images for this README
eval/       Evaluation script and test set
rag/        Loader, embedder, vector stores, LLM and pipeline
scripts/    Smoke and answer tests
```
