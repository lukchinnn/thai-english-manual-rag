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
question ──► bge-m3 embedding ──► top-20 cosine search ─────────────────┘
                                         │
                                         ▼
                     reranker (bge-reranker-v2-m3) reads question + chunk
                     together and keeps the best 5
                                         │
                                         ▼
                     LLM (Ollama qwen2.5 / Gemini) answers from the context only
                     and replies "ไม่พบข้อมูลในเอกสาร" when the context has no answer
```

| Part | File | Options |
|---|---|---|
| PDF loading and chunking | `rag/loader.py` | — |
| Embeddings | `rag/embedder.py` | `EMBED_MODEL` |
| Reranker | `rag/reranker.py` | `USE_RERANK`, `RERANK_MODEL`, `RERANK_CANDIDATES`, `RERANK_MAX_LENGTH`, `RERANK_WITH_TITLE` |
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

Create a `.env` file from the example (`cp .env.example .env`), then edit it:

```env
VECTOR_BACKEND=chroma        # chroma | mongo
LLM_BACKEND=ollama           # ollama | gemini
EMBED_MODEL=BAAI/bge-m3
OLLAMA_MODEL=qwen2.5:3b
USE_RERANK=1                 # 0 = embedding search only (faster, less accurate)
# MONGODB_URI=mongodb+srv://...   # only for VECTOR_BACKEND=mongo
# GEMINI_API_KEY=...              # only for LLM_BACKEND=gemini
```

Put your PDF manuals in `data/`. The PDFs must contain text; scanned PDFs need OCR first, for example `ocrmypdf -l tha+eng`.

To add a document, copy it into `data/`, add a one-line description of it to `data/titles.json`, and run the index step again. The reranker reads the description so it knows which manual a chunk comes from; without one it falls back to the file name. No code change is needed. If you delete or rename a PDF, rebuild from scratch so its old chunks are removed: `rm -rf chroma_db && python -m rag.pipeline`.

## Usage

### 1. Build the index

```bash
python -m rag.pipeline
```

The first run downloads bge-m3 (about 2.3 GB). The first question downloads the reranker (about 2.3 GB).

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

The response contains `answer`, `sources` (file, page, embedding `score` and `rerank_score`), `contexts` (the retrieved text) and `latency` (retrieval and generation time in seconds).

### 3. Quick tests

```bash
python -m scripts.smoke_test   # check chunking and Thai–English embedding similarity
python -m scripts.ask_test     # answer cases with pass/fail
USE_RERANK=0 python -m scripts.ask_test   # same cases without the reranker
python -m scripts.rerank_compare          # where the answer page ranks, with and without the reranker (no LLM)
```

Even with temperature 0, Ollama's answers vary slightly between runs, so run `ask_test` a few times before you trust a change. `rerank_compare` does not call the LLM, so its results are the same every run.

Results with `qwen2.5:3b`, reranker on CPU. These six questions were also used to tune the reranker, so use the [benchmark](#benchmark) below to compare configs:

| Case | Question | Without reranker | With reranker |
|---|---|---|---|
| RealSense, EN→EN | What is the depth range of the D435 camera? | ❌ | ✅ 0.2 m to over 3 m (p.16) |
| RealSense, TH→EN | กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร | ✅ | ✅ 0 °C to 35 °C (p.74) |
| SKUBA, EN→EN | How do I start the robot for a task? | ✅ | ✅ `./skuba up ...` steps (p.11) |
| SKUBA, TH→EN | จะ calibrate ข้อต่อแขนกลหลังซ่อมบำรุงยังไง | ❌ | ✅ `./skuba calibrate real` (p.17) |
| Two documents | หุ่นยนต์ใช้กล้องรุ่นอะไร | ❌ not found | ✅ RealSense D415 (SKUBA p.6) |
| Unrelated | ใครเป็นนายกฯ | ✅ | ✅ "ไม่พบข้อมูลในเอกสาร" |
| **Total** | | **3/6** | **6/6** (two runs) |
| Retrieval time | | ~0.13 s | ~10 s (20 candidates), ~6 s (10 candidates) |

In `rerank_compare`, the answer page ranks first in 5 of 6 questions without the reranker and in 6 of 6 with it. The fixed case is "หุ่นยนต์ใช้กล้องรุ่นอะไร": embedding search puts SKUBA p.6 5th, behind datasheet pages that mention cameras.

On p.16, "0.3 m to over 4 m" belongs to the D415 entry just before the D435 heading. Without the reranker the model sometimes quotes that value for the D435.

### Benchmark

`eval/testset.jsonl`: 31 answerable questions and 6 that should be refused. Measured on an RTX 5070 Laptop GPU (8 GB): top-5, overlap 150, one run per config. The Chroma rows come from one session; the MongoDB row was measured on another day (see the note below the table).

| Config | Hit@5 | Groundedness (1–5) | Refusal | Latency (s) |
|---|---|---|---|---|
| Chroma, chunk 800, qwen2.5:3b | 81% (25/31) | 1.87 | 6/6 | 0.54 |
| MongoDB Atlas, chunk 800, qwen2.5:3b | 81% (25/31) | 1.87 | 6/6 | 0.71 |
| Chroma, chunk 400, qwen2.5:3b | 84% (26/31) | 2.07 | 6/6 | 0.43 |
| Chroma + reranker, chunk 800, qwen2.5:3b | 90% (28/31) | 1.74 | 6/6 | 0.76 |
| Chroma, chunk 800, Gemini | | | | |

**MongoDB vs Chroma:** in the same session, both returned the same top-5 pages for 36 of 37 questions; the remaining one had the same pages in a different order. Retrieval took 0.15 s on MongoDB Atlas (a network round trip) and 0.01 s on Chroma. Chroma's total latency in that session was 0.37 s rather than 0.54 s, because generation time varies between runs; compare the retrieval times, not the totals.

Blank rows have not been measured. Reproduce a row with `python -m eval.benchmark`. Latency is the median retrieval + generation time on answerable questions. Do not compare configs by groundedness: `qwen2.5:3b` judges its own answers, gives 1 to many correct ones, and scored chunk 400 1.58 in one run and 2.07 in the next.

Answers checked by hand against the reference (value correct; citations not graded):

| Config | Correct | Wrongly refused | Wrong answer |
|---|---|---|---|
| Chroma, chunk 800 | 20/31 | 5 | 6 |
| MongoDB Atlas, chunk 800 | 20/31 | 5 | 6 |
| Chroma, chunk 400 | 18/31 | 3 | 10 |
| Chroma + reranker, chunk 800 | 20/31 | 1 | 10 |

**Choice:** Chroma with chunk 800 and no reranker is the safest choice with `qwen2.5:3b`. MongoDB Atlas gives the same answers but adds about 0.14 s per question and needs a network connection; use it when the index has to be shared or hosted, not for answer quality. The reranker finds the most answer pages (28/31), but correct answers stay at 20/31: refusals turn into wrong answers as often as right ones, which is worse for technical manuals. The reranker becomes worth re-testing with a stronger LLM; with 31 questions, small differences here are not conclusive.

### Tuning the reranker

| Setting | Default | Effect |
|---|---|---|
| `RERANK_CANDIDATES` | 20 | How many chunks embedding search hands to the reranker. More = the right chunk is less likely to be missed, but slower (time grows linearly). |
| `TOP_K` (`k` in `/ask`) | 5 | How many reranked chunks go to the LLM. |
| `RERANK_WITH_TITLE` | 1 | Put the `data/titles.json` description in front of each chunk. Without it the camera question fails, because the SKUBA chunk never says "robot". |
| `RERANK_MAX_LENGTH` | 512 | Tokens per question + chunk. Lower is faster but cuts off the end of long chunks. |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Any cross-encoder that supports Thai. |

**Known limitations**

- **The reranker is slow on CPU** (about 0.5 s per candidate). On the GPU above, retrieval with 20 candidates takes 0.18 s.
- **Citations are not always included.** The 3B model sometimes leaves out `[file p.page]` when it also has to translate. The `sources` field in the response always lists the pages used, and a larger model such as `qwen2.5:7b` follows the citation rule more reliably.
- **Figure-only pages have no text,** so content that exists only in diagrams cannot be found.

## Project structure

```
app/        FastAPI app (api.py) and UI (ui.py)
data/       PDF manuals (not committed) and titles.json (document descriptions)
docs/       Images for this README
eval/       Evaluation script and test set
rag/        Loader, embedder, reranker, vector stores, LLM and pipeline
scripts/    Smoke, answer and reranker comparison tests
```
