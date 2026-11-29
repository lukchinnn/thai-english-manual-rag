"""เทียบการค้นหาแบบ embedding อย่างเดียว กับ embedding + reranker (ไม่เรียก LLM ผลจึงเหมือนเดิมทุกรอบ)
รันจาก root ของโปรเจกต์: python -m scripts.rerank_compare

ดูว่าหน้าที่มีคำตอบจริงขึ้นมาอยู่อันดับที่เท่าไรใน top-k"""
import time
from rag.pipeline import retrieve

K = 5

# (คำถาม, หน้าที่มีคำตอบ {(ไฟล์ขึ้นต้นด้วย, หน้า)}) — set ว่าง = คำถามที่ไม่เกี่ยว
CASES = [
    ("What is the depth range of the D435 camera?",   {("Intel", 16)}),
    ("กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร",           {("Intel", 74)}),
    ("How do I start the robot for a task?",          {("SKUBA", 7), ("SKUBA", 11)}),
    ("จะ calibrate ข้อต่อแขนกลหลังซ่อมบำรุงยังไง",       {("SKUBA", 17)}),
    ("หุ่นยนต์ใช้กล้องรุ่นอะไร",                       {("SKUBA", 6)}),
    ("หุ่นยนต์ใช้ LiDAR รุ่นอะไร",                     {("SKUBA", 5)}),
    ("ใครเป็นนายกฯ",                                  set()),
]

def rank_of(hits, answers):
    for i, h in enumerate(hits, 1):
        if (h["source"].split("-")[0], h["page"]) in answers:
            return i
    return None

def fmt(rank):
    return "ไม่ติด top-%d" % K if rank is None else f"อันดับ {rank}"

retrieve("warm up", K, use_rerank=True)   # โหลดโมเดลก่อน จะได้ไม่นับเวลาโหลดเป็นเวลาค้น

totals = {False: [0, 0.0], True: [0, 0.0]}   # [จำนวนข้อที่หน้าคำตอบอยู่อันดับ 1, เวลารวม]
answerable = [c for c in CASES if c[1]]

for q, answers in CASES:
    print("=" * 90)
    print("Q:", q)
    for use_rerank in (False, True):
        t = time.perf_counter()
        hits = retrieve(q, K, use_rerank=use_rerank)
        dt = time.perf_counter() - t
        totals[use_rerank][1] += dt
        r = rank_of(hits, answers)
        if r == 1:
            totals[use_rerank][0] += 1
        name = "rerank   " if use_rerank else "embedding"
        key = "rerank_score" if use_rerank else "score"
        top = [(h["source"].split("-")[0], h["page"], round(h[key], 3)) for h in hits]
        status = "(ไม่มีคำตอบในเอกสาร)" if not answers else fmt(r)
        print(f"  {name} {dt:5.2f}s  {status:16} {top}")

print("=" * 90)
for use_rerank in (False, True):
    hit1, secs = totals[use_rerank]
    name = "embedding + reranker" if use_rerank else "embedding อย่างเดียว"
    print(f"{name:22}: หน้าคำตอบอยู่อันดับ 1 = {hit1}/{len(answerable)} ข้อ, "
          f"เวลาค้นเฉลี่ย {secs / len(CASES):.2f}s")
