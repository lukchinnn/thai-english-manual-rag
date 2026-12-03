# Thai–English Manual RAG

[![tests](https://github.com/lukchinnn/thai-english-manual-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/lukchinnn/thai-english-manual-rag/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A chatbot that answers questions about a robot's manuals in Thai or English, shows the page each answer came from, and says "not found" instead of guessing.** It runs on a single laptop GPU, with no paid API.

![Demo: a Thai question answered from an English datasheet with page citations, then a question the documents cannot answer is refused](docs/images/demo.gif)

## The problem

Team SKUBA builds a RoboCup@Home service robot. The setup steps and hardware specs live in two English PDFs: a [25-page team guide](data/SKUBA-Cheesecake-Documentation.pdf) and a 169-page Intel RealSense camera datasheet. Most team members ask questions in Thai. Keyword search fails across languages, and a general-purpose chatbot makes up specs it doesn't know.

## What it does

- **Answers Thai questions from English documents.** Multilingual embeddings (bge-m3) match a Thai question to the English passage that answers it.
- **Cites its source.** The model answers only from the retrieved pages and returns the file and page number with every answer.
- **Refuses when the documents don't have the answer.** It replied "ไม่พบข้อมูลในเอกสาร" ("not found in the documents") to all 6 out-of-scope test questions, including near misses such as the camera's price.
- **Runs locally.** Qwen2.5-3B on Ollama answers in about 0.6 s on an 8 GB laptop GPU. The vector store (Chroma or MongoDB Atlas) and the LLM (Ollama or Gemini) can be swapped with one setting.
- **Measured, not assumed.** A 37-question bilingual test set, four configurations compared, and every answer checked by hand.

## Results

Default configuration, on 31 questions with a known answer (19 in Thai, 12 in English) and 6 that should be refused:

| Metric | Result |
|---|---|
| Correct answers (checked by hand) | **20 / 31 (65%)** |
| Out-of-scope questions refused | **6 / 6** |
| Page with the answer among the 5 retrieved | 25 / 31 (81%) |
| Median time per answer | 0.58 s |

How the configurations compare:

| Configuration | Answer page retrieved | Correct | Wrongly said "not found" | Wrong answer | Median time |
|---|---|---|---|---|---|
| **Chroma, 800-character chunks (default)** | 25 / 31 | **20** | 5 | **6** | 0.58 s |
| Chroma, 400-character chunks | 26 / 31 | 19 | 4 | 8 | 0.47 s |
| Chroma, 800 + reranker | **28 / 31** | **20** | 1 | 10 | 0.72 s |

**What the numbers show**

1. **The LLM is the bottleneck, not search.** A reranker raised the share of questions whose answer page was retrieved from 81% to 90%, yet correct answers stayed at 20. The 3B model still mixes up values from neighbouring table rows, for example quoting the D405's depth range for the D455.
2. **A wrong spec is worse than "not found".** In a robot manual, a confident wrong answer can damage hardware, so the default is the configuration with the fewest wrong answers (6, no reranker).
3. **MongoDB Atlas returns the same results as local Chroma** (identical top 5 pages for 36 of 37 questions) but adds about 0.14 s of network time per question. Chroma is the default; Atlas fits a shared or hosted deployment.

Method, raw logs and other experiments: [docs/experiments.md](docs/experiments.md).

## How it works

```mermaid
flowchart LR
    A["PDF manuals"] --> B["Split into 800-character chunks,<br/>tagged with file and page"]
    B --> C["bge-m3 embeddings"]
    C --> D[("Chroma or<br/>MongoDB Atlas")]
    Q["Question in Thai or English"] --> E["bge-m3 embedding"]
    E --> D
    D -->|"5 closest chunks"| F["Qwen2.5-3B on Ollama"]
    F --> G["Answer with file and page,<br/>or 'not found'"]
```

| Layer | Technology |
|---|---|
| Embeddings | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (multilingual, 1024 dimensions) |
| Vector store | ChromaDB (local) or MongoDB Atlas Vector Search |
| Reranker (optional) | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| LLM | Qwen2.5-3B on Ollama, or Gemini 2.5 Flash |
| Interfaces | Gradio chat UI, FastAPI REST API |
| Quality | Hand-graded evaluation set, pytest, GitHub Actions |

## Quickstart

**Requirements:** Python 3.10+ and [Ollama](https://ollama.com). An NVIDIA GPU is recommended: all results were measured on an 8 GB laptop GPU. A CPU also works, but answers are slower.

```bash
git clone https://github.com/lukchinnn/thai-english-manual-rag.git
cd thai-english-manual-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:3b
```

**Documents.** The SKUBA guide is included in `data/`. The Intel datasheet is not redistributed: download *Intel RealSense D400 Series Datasheet, revision 017 (September 2023, document 337029-017)* from Intel or RealSense and save it as `data/Intel-RealSense-D400-Series-Datasheet-September-2023.pdf`. The evaluation's page numbers follow revision 017; check your copy with `cd data && sha256sum -c --ignore-missing SHA256SUMS`. Without it, the app answers from the SKUBA guide only.

```bash
python -m rag.pipeline        # build the index (the first run downloads bge-m3, about 2.3 GB)
python -m app.ui              # chat UI at http://127.0.0.1:7860
uvicorn app.api:app           # REST API, interactive docs at http://127.0.0.1:8000/docs
```

### REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/ask` | `{"question": "...", "k": 5}` → answer, sources (file, page, score), retrieved text, latency |
| `POST` | `/ingest` | Re-index `data/`. Needs the `X-API-Key` header; disabled unless `API_KEY` is set in `.env` |

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร"}'
```

### Configuration (`.env`)

| Setting | Default | Purpose |
|---|---|---|
| `VECTOR_BACKEND` | `chroma` | `chroma` (local files) or `mongo` (MongoDB Atlas) |
| `LLM_BACKEND` | `ollama` | `ollama` (local) or `gemini` (needs `GEMINI_API_KEY`) |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Any Ollama model |
| `TOP_K` | `5` | Chunks passed to the LLM |
| `USE_RERANK` | `0` | `1` turns on the reranker (about 2.3 GB more; see [results](#results)) |
| `API_KEY` | not set | Enables `POST /ingest` |
| `MONGODB_URI` | not set | Required when `VECTOR_BACKEND=mongo` |

**MongoDB Atlas:** set `VECTOR_BACKEND=mongo` and `MONGODB_URI`, add your IP address under *Network Access* in Atlas, run `python -m rag.pipeline`, then create the vector index once:

```bash
python -c "from rag.mongo_store import MongoStore; MongoStore().create_index()"
```

**Adding a document:** copy the PDF into `data/`, add a one-line description to `data/titles.json` (the reranker uses it to tell manuals apart), then rebuild the index with `rm -rf chroma_db && python -m rag.pipeline`. Rebuilding from scratch removes chunks of files that were renamed or deleted.

## Development

```bash
pip install -r requirements-dev.txt
pytest                        # 25 unit tests; no GPU or model download needed

python -m eval.benchmark --name chroma_800 --size 800 --out runs   # re-run the evaluation (needs the models and both PDFs)
```

The tests replace the models, vector store and LLM with fakes, so they also run on GitHub Actions. `scripts/` holds quick manual checks against the real models.

```
app/        Gradio chat UI (ui.py) and FastAPI app (api.py)
rag/        Loading and chunking, embeddings, vector stores, reranker, LLM, pipeline
eval/       Test set, benchmark script, hand grades and run logs
tests/      Unit tests
scripts/    Manual checks against the real models
data/       PDFs, their descriptions (titles.json) and checksums
docs/       Experiment write-up and images
```

## Limitations and next steps

- **Answer accuracy is limited by the 3B model** (20 of 31). It sometimes picks a value from the wrong table row, leaves out the citation, or replies in Chinese. Next: test a larger model such as `qwen2.5:7b`.
- **Exact model numbers.** Embeddings treat D415, D435 and D455 as near-synonyms. Hybrid search (BM25 + embeddings) should help.
- **Pages that only contain figures have no extractable text**, so diagram-only content cannot be found.
- **The test set is small.** With 31 questions, a difference of one or two answers between configurations is within run-to-run variation.
- **`POST /ingest` runs synchronously** and the request waits until indexing finishes.

## License

Code: [MIT](LICENSE). The SKUBA documentation in `data/` belongs to Team SKUBA and is included with the team's permission. The Intel datasheet belongs to Intel and is not included.
