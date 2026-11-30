import json, statistics
from rag.pipeline import retrieve, ask
from rag.llm import generate

JUDGE = """ให้คะแนน 1-5 ว่า ANSWER อิงจาก CONTEXT แค่ไหน
5 = ทุกข้อความมีใน CONTEXT, 1 = แต่งขึ้นเองเกือบทั้งหมด
ตอบเป็นตัวเลขตัวเดียว"""

rows = [json.loads(l) for l in open("eval/testset.jsonl", encoding="utf-8")]
hit, ground, lat, refuse_ok = [], [], [], []
for r in rows:
    if r["source"] is None:                      # คำถามที่ควรตอบว่าไม่พบ
        refuse_ok.append("ไม่พบ" in ask(r["q"])["answer"])
        continue
    hits = retrieve(r["q"], k=5)
    hit.append(any(h["source"] == r["source"] and abs(h["page"] - r["page"]) <= 1 for h in hits))
    out = ask(r["q"])
    lat.append(sum(out["latency"].values()))
    score = generate(JUDGE, f"CONTEXT:\n{chr(10).join(out['contexts'])}\n\nANSWER:\n{out['answer']}")
    digits = [c for c in score if c.isdigit()]
    if digits:
        ground.append(int(digits[0]))

print(f"Hit@5          : {sum(hit)/len(hit):.0%}  (n={len(hit)})")
print(f"Groundedness   : {statistics.mean(ground):.2f} / 5")
print(f"Refusal correct: {sum(refuse_ok)}/{len(refuse_ok)}")
print(f"Latency median : {statistics.median(lat):.2f} s")