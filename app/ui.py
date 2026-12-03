import gradio as gr
from rag.pipeline import ask

def chat(message, history):
    r = ask(message)
    refs = "\n".join(
        f"- {s['source']} p.{s['page']} "
        + (f"(rerank {s['rerank_score']:.2f})" if s["rerank_score"] is not None else f"(cosine {s['score']:.2f})")
        for s in r["sources"])
    t = r["latency"]
    return f"{r['answer']}\n\n**แหล่งที่มา / Sources**\n{refs}\n\n_ค้น {t['retrieve_s']}s · ตอบ {t['generate_s']}s_"

demo = gr.ChatInterface(
    chat,
    title="Robot Manual Assistant",
    description="ถามเรื่อง setup และ spec ของหุ่นยนต์ SKUBA และกล้อง Intel RealSense ได้ทั้งภาษาไทยและอังกฤษ "
                "· Ask in Thai or English; every answer cites its source page.",
    examples=["กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร",
              "How do I start the robot for a task?",
              "ตอนทำ Smile Check ต้องเห็นไฟ LED กี่ดวง สีอะไร",
              "กล้อง D435 ราคากี่บาท"],   # not in the documents: should be refused
)

if __name__ == "__main__":
    demo.launch()
