import json
from functools import lru_cache
from pathlib import Path
from pypdf import PdfReader

@lru_cache
def _titles(folder: str) -> dict:
    path = Path(folder) / "titles.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def doc_title(source: str, folder: str = "data") -> str:
    """One-line description of a PDF from data/titles.json, or its file name if none is given.
    The reranker reads it to know which manual a chunk comes from (robot manual vs. camera datasheet)."""
    return _titles(folder).get(source) or Path(source).stem.replace("-", " ").replace("_", " ")

def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of `size` characters; consecutive chunks share `overlap` characters."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    text = " ".join(text.split())          # collapse line breaks and repeated spaces
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start:start + size])
        if start + size >= len(text):      # reached the end: another chunk would only repeat this one's tail
            break
    return chunks

def load_pdfs(folder: str = "data", size: int = 800, overlap: int = 150) -> list[dict]:
    """Read every PDF in `folder` and return chunks tagged with their file name and page number."""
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
