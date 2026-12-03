"""วัด config บนเครื่อง local ทีละแบบ (เกณฑ์เดียวกับ run_eval.py) รันจาก root ของโปรเจกต์:
    python -m eval.benchmark --name chroma800 --size 800 --out ~/rag_bench
    python -m eval.benchmark --name chroma400 --size 400 --out ~/rag_bench
    python -m eval.benchmark --name rerank800 --size 800 --rerank --out ~/rag_bench
    python -m eval.benchmark --name mongo800 --backend mongo --out ~/rag_bench
Chroma: index แยกไว้ใน --out ไม่แตะ ./chroma_db
MongoDB: ใช้ collection rag.chunks ที่ ingest + create_index() ไว้แล้ว (ไม่เขียนข้อมูล)
  chunk ใน MongoDB ต้องตรงกับ --size/--overlap ไม่งั้นสคริปต์จะหยุด"""
import argparse, json, os, statistics, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--size", type=int, default=800)
p.add_argument("--overlap", type=int, default=150)   # คงที่ เพื่อเปลี่ยนทีละตัวแปร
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

# fp16 ทุก config: fp32 ทำให้ bge-m3 + reranker + qwen เกิน VRAM 8 GB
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
pipeline.get_store = lambda: store          # ให้ ask() ใช้ index ของการทดลองนี้
print(a.name, "chunks", len(chunks), "cuda", torch.cuda.is_available(), flush=True)

# warm-up ไม่นับเวลาโหลดโมเดล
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
