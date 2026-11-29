"""ทดสอบ ask() 3 แบบ — รันจาก root ของโปรเจกต์: python -m scripts.ask_test
(ต้อง ingest ไว้ก่อนแล้ว: python -m rag.pipeline)"""
from rag.pipeline import ask

CASES = [
    ("1. มีคำตอบในเอกสาร (EN→EN)", "What is the depth range of the D435 camera?"),
    ("2. ถามไทย เอกสารอังกฤษ (TH→EN)", "กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร"),
    ("3. ไม่เกี่ยวเลย → ต้องตอบไม่พบ", "ใครเป็นนายกฯ"),
]

for label, q in CASES:
    r = ask(q)
    print("=" * 80)
    print(label)
    print("Q:", q)
    print("top scores:", [round(s["score"], 3) for s in r["sources"]])
    print("pages:", [s["page"] for s in r["sources"]])
    print("latency:", r["latency"])
    print("A:", r["answer"])
