# Thai–English Manual RAG

Ask questions about technical manuals in **Thai or English** and get answers that cite the source file and page. The manuals can be in English while the question is in Thai.

Retrieval uses the multilingual [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) embedding model, so a Thai question such as "กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร" finds the English passage about operating temperature.

The current index covers two documents (431 chunks):

| Document | Pages | Contents |
|---|---|---|
| Intel RealSense D400 Series Datasheet (Sep 2023) | 169 | Camera specs, depth range, thermal limits |
| SKUBA Cheesecake System Documentation | 25 | RoboCup@Home robot: tech stack, hardware, how to run tasks, calibration |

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

To add a document, copy it into `data/` and run the index step again. No code change is needed. If you delete or rename a PDF, rebuild from scratch so its old chunks are removed: `rm -rf chroma_db && python -m rag.pipeline`.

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
python -m scripts.ask_test     # answer cases with pass/fail
```

Results of `ask_test` with `qwen2.5:3b` (usually 5 of 6 pass). Even with temperature 0, Ollama's answers vary slightly between runs, so a case can pass in one run and fail in the next. Run the test a few times before you trust a change:

| Case | Question | Result |
|---|---|---|
| RealSense, EN→EN | What is the depth range of the D435 camera? | ✅ 0.3 m to over 4 m (p.16) |
| RealSense, TH→EN | กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร | ✅ 0 °C to 35 °C (p.74) |
| SKUBA, EN→EN | How do I start the robot for a task? | ✅ `./skuba up ...` steps (p.7, p.11) |
| SKUBA, TH→EN | จะ calibrate ข้อต่อแขนกลหลังซ่อมบำรุงยังไง | ✅ `./skuba calibrate real` (p.17) |
| Two documents | หุ่นยนต์ใช้กล้องรุ่นอะไร | ❌ says not found; the answer (D415) is on SKUBA p.6 |
| Unrelated | ใครเป็นนายกฯ | ✅ "ไม่พบข้อมูลในเอกสาร" |

**Known limitations**

- **A large document crowds out a small one.** Almost every chunk of the 169-page datasheet is about cameras, so a camera question about the robot returns mostly datasheet chunks. SKUBA p.6 ranks only 5th, and the 3B model misses it. Planned fixes: filter by document, and add a reranker.
- **Citations are not always included.** The 3B model sometimes leaves out `[file p.page]` when it also has to translate. The `sources` field in the response always lists the pages used, and a larger model such as `qwen2.5:7b` follows the citation rule more reliably.
- **Figure-only pages have no text,** so content that exists only in diagrams cannot be found.

## Project structure

```
app/        FastAPI app (api.py) and UI (ui.py)
data/       PDF manuals (not committed)
docs/       Images for this README
eval/       Evaluation script and test set
rag/        Loader, embedder, vector stores, LLM and pipeline
scripts/    Smoke and answer tests
```
