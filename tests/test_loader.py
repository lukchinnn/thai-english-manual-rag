import json

import pytest

from rag.loader import doc_title, load_pdfs, split_text

def test_split_text_collapses_whitespace():
    assert split_text("a  b\n\nc\t d", size=100, overlap=10) == ["a b c d"]

def test_split_text_chunks_overlap():
    text = "".join(chr(ord("a") + i % 26) for i in range(250))
    chunks = split_text(text, size=100, overlap=20)
    assert [len(c) for c in chunks] == [100, 100, 90]
    for prev, cur in zip(chunks, chunks[1:]):
        assert prev[-20:] == cur[:20]          # each chunk starts with the last 20 chars of the previous one
    assert "".join(c[20:] if i else c for i, c in enumerate(chunks)) == text

def test_split_text_no_chunk_inside_the_previous_one():
    # 820 chars with size 800 / overlap 150: a third chunk would only repeat the tail of the second.
    chunks = split_text("x" * 820, size=800, overlap=150)
    assert [len(c) for c in chunks] == [800, 170]

def test_split_text_short_text_is_one_chunk():
    assert split_text("short page", size=800, overlap=150) == ["short page"]

@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_split_text_empty(text):
    assert split_text(text) == []

def test_split_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_text("abc", size=100, overlap=100)

def test_load_pdfs_tags_source_and_page(tmp_path, make_pdf):
    make_pdf(tmp_path / "manual.pdf", ["Kobuki base setup", "LiDAR range 25 m"])
    chunks = load_pdfs(str(tmp_path))
    assert [(c["id"], c["source"], c["page"]) for c in chunks] == [
        ("manual-p1-0", "manual.pdf", 1),
        ("manual-p2-0", "manual.pdf", 2),
    ]
    assert "LiDAR range 25 m" in chunks[1]["text"]

def test_doc_title_reads_titles_json(tmp_path):
    (tmp_path / "titles.json").write_text(json.dumps({"robot.pdf": "Robot manual"}), encoding="utf-8")
    assert doc_title("robot.pdf", folder=str(tmp_path)) == "Robot manual"

def test_doc_title_falls_back_to_file_name(tmp_path):
    assert doc_title("Intel-RealSense_Datasheet.pdf", folder=str(tmp_path)) == "Intel RealSense Datasheet"
