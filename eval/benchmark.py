"""Benchmark one RAG configuration on eval/testset.jsonl. Run from the repository root:
    python -m eval.benchmark --name chroma800 --size 800 --out ~/rag_bench
    python -m eval.benchmark --name chroma400 --size 400 --out ~/rag_bench
    python -m eval.benchmark --name rerank800 --size 800 --rerank --out ~/rag_bench
    python -m eval.benchmark --name mongo800 --backend mongo --out ~/rag_bench
Chroma: builds a separate index under --out and does not touch ./chroma_db.
MongoDB: reads the rag.chunks collection built by `python -m rag.pipeline` + create_index() and writes nothing.
  Its chunks must match --size/--overlap, otherwise the script stops.
Writes <out>/<name>.json with a summary and every answer, for checking answers by hand."""
import argparse, json, os, statistics, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--size", type=int, default=800)
p.add_argument("--overlap", type=int, default=150)   # kept fixed so only one variable changes per run
p.add_argument("--rerank", action="store_true")
p.add_argument("--backend", choices=["chroma", "mongo"], default="chroma")
p.add_argument("--out", required=True)
a = p.parse_args()
os.environ.update(VECTOR_BACKEND=a.backend, LLM_BACKEND="ollama", OLLAMA_MODEL="qwen2.5:3b")

import torch
from rag import pipeline
from rag.embedder import embed, _model as embed_model
from rag.llm import generate
from rag.loader import load_pdfs
from rag.stores import ChromaStore
from rag.reranker import _model as rerank_model

JUDGE = """ให้คะแนน 1-5 ว่า ANSWER อิงจาก CONTEXT แค่ไหน
5 = ทุกข้อความมีใน CONTEXT, 1 = แต่งขึ้นเองเกือบทั้งหมด
ตอบเป็นตัวเลขตัวเดียว"""

# fp16 for every config: in fp32, bge-m3 + reranker + qwen2.5:3b do not fit in 8 GB of VRAM
embed_model().half()
if a.rerank:
    rerank_model().half()

out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
chunks = load_pdfs("data", a.size, a.overlap)
if a.backend == "mongo":
    from rag.mongo_store import MongoStore
    store = MongoStore()
    stored = set(store.col.distinct("_id"))
    if stored != {c["id"] for c in chunks}:
        raise SystemExit(f"MongoDB มี {len(stored)} chunks ไม่ตรงกับ {len(chunks)} chunks ของ --size {a.size}: "
                         "รัน python -m rag.pipeline ด้วย VECTOR_BACKEND=mongo ก่อน")
else:
    store = ChromaStore(path=str(out / f"db_{a.name}"))
    store.add(chunks, embed([c["text"] for c in chunks]))
pipeline.get_store = lambda: store          # make ask() use this run's index
print(a.name, "chunks", len(chunks), "cuda", torch.cuda.is_available(), flush=True)

# warm-up, so model loading is not counted as latency
pipeline.ask("warm up", use_rerank=a.rerank)

rows = [json.loads(l) for l in open("eval/testset.jsonl", encoding="utf-8")]
log = []
for i, r in enumerate(rows, 1):
    o = pipeline.ask(r["q"], 5, a.rerank)
    s = o["sources"]
    rec = {**r, "got": o["answer"], "pages": [(x["source"][:5], x["page"]) for x in s], "latency": o["latency"]}
    if r["source"] is None:
        rec["refused"] = "ไม่พบ" in o["answer"]
    else:
        near = [x for x in s if x["source"] == r["source"] and abs(x["page"] - r["page"]) <= 1]
        rec["hit"] = bool(near)
        rec["hit_exact"] = any(x["page"] == r["page"] for x in near)
        rec["false_refusal"] = "ไม่พบ" in o["answer"]
        score = generate(JUDGE, f"CONTEXT:\n{chr(10).join(o['contexts'])}\n\nANSWER:\n{o['answer']}")
        d = [c for c in score if c in "12345"]
        rec["ground"] = int(d[0]) if d else None
    log.append(rec)
    print(f"{i}/{len(rows)}", o["latency"], flush=True)

ans = [x for x in log if x["source"]]; no = [x for x in log if not x["source"]]
g = [x["ground"] for x in ans if x["ground"]]
med = lambda k: round(statistics.median(x["latency"][k] for x in ans), 2)
summary = {
    "name": a.name, "chunks": len(chunks), "n": len(ans),
    "hit": sum(x["hit"] for x in ans), "hit_exact": sum(x["hit_exact"] for x in ans),
    "ground": round(statistics.mean(g), 2), "ground_n": len(g),
    "false_refusal": sum(x["false_refusal"] for x in ans),
    "refused": sum(x["refused"] for x in no), "refuse_n": len(no),
    "latency": round(statistics.median(sum(x["latency"].values()) for x in ans), 2),
    "retrieve_s": med("retrieve_s"), "generate_s": med("generate_s"),
}
(out / f"{a.name}.json").write_text(json.dumps({"summary": summary, "log": log}, ensure_ascii=False, indent=1), encoding="utf-8")
print("SUMMARY", json.dumps(summary))
