import json
from functools import lru_cache
from pathlib import Path
from pypdf import PdfReader

@lru_cache
def _titles(folder: str = "data") -> dict:
    path = Path(folder) / "titles.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def doc_title(source: str) -> str:
    """คำอธิบายเอกสารจาก data/titles.json ถ้าไม่มีให้ใช้ชื่อไฟล์แทน
    reranker ใช้ข้อความนี้ให้รู้ว่า chunk มาจากเอกสารอะไร (เช่น คู่มือหุ่นยนต์ หรือ datasheet กล้อง)"""
    return _titles().get(source) or Path(source).stem.replace("-", " ").replace("_", " ")

def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())          # ยุบช่องว่าง/ขึ้นบรรทัดซ้ำ
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text), 1), step) if text[i:i + size].strip()]

def load_pdfs(folder: str = "data", size: int = 800, overlap: int = 150) -> list[dict]:
    chunks = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            for j, piece in enumerate(split_text(page.extract_text() or "", size, overlap)):
                chunks.append({
                    "id": f"{pdf.stem}-p{page_no}-{j}",
                    "text": piece,
                    "source": pdf.name,
                    "page": page_no,
                })
    return chunks