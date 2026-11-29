import gradio as gr
from rag.pipeline import ask

def chat(message, history):
    r = ask(message)
    refs = "\n".join(f"- {s['source']} p.{s['page']} (score {s['score']:.2f})" for s in r["sources"])
    t = r["latency"]
    return f"{r['answer']}\n\n**แหล่งที่มา**\n{refs}\n\n_ค้น {t['retrieve_s']}s · ตอบ {t['generate_s']}s_"

gr.ChatInterface(chat, title="ถามคู่มือเครื่องจักร",
                 examples=["กล้อง D435 ใช้งานได้ที่อุณหภูมิเท่าไร",
                           "What is the depth range of the D435 camera?",
                           "How do I start the robot for a task?",
                           "จะ calibrate ข้อต่อแขนกลหลังซ่อมบำรุงยังไง"]
                 ).launch()