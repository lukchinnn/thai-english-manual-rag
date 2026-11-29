"""ทดสอบ ask() กับเอกสารใน data/ — รันจาก root ของโปรเจกต์: python -m scripts.ask_test
(ต้อง ingest ไว้ก่อนแล้ว: python -m rag.pipeline)

แต่ละเคสมีคำที่ต้องเจอในคำตอบ (ไม่สนตัวพิมพ์เล็กใหญ่) ถ้าเจอครบถือว่าผ่าน"""
from rag.pipeline import ask

NOT_FOUND = "ไม่พบข้อมูลในเอกสาร"

# (ชื่อเคส, คำถาม, คำที่ต้องเจอในคำตอบ)
CASES = [
    ("RealSense EN→EN",             "What is the depth range of the D435 camera?", ["0.2", "3 m"]),  # p.16: 0.3–4 m เป็นของ D415
    ("RealSense TH→EN",             "กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร",         ["0", "35"]),
    ("SKUBA EN→EN",                 "How do I start the robot for a task?",        ["skuba up"]),
    ("SKUBA TH→EN",                 "จะ calibrate ข้อต่อแขนกลหลังซ่อมบำรุงยังไง",     ["calibrate real"]),
    ("หลายเอกสาร (ต้องเลือก SKUBA)", "หุ่นยนต์ใช้กล้องรุ่นอะไร",                     ["d415"]),
    ("ไม่เกี่ยว → ต้องตอบไม่พบ",       "ใครเป็นนายกฯ",                                [NOT_FOUND]),
]

passed = 0
for label, q, expected in CASES:
    r = ask(q)
    ok = all(e.lower() in r["answer"].lower() for e in expected)
    passed += ok
    print("=" * 80)
    print(("✅ PASS" if ok else "❌ FAIL"), "|", label)
    print("Q:", q)
    key = "rerank_score" if r["sources"] and r["sources"][0]["rerank_score"] is not None else "score"
    print(f"hits ({key}):", [(s["source"].split("-")[0], s["page"], round(s[key], 3)) for s in r["sources"]])
    print("latency:", r["latency"])
    print("A:", r["answer"])

print("=" * 80)
print(f"ผ่าน {passed}/{len(CASES)} เคส")
