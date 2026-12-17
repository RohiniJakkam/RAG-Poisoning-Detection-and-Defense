"""F2 - Split each document into small, fixed-size, overlapping text pieces."""
from config import CHUNK_OVERLAP, CHUNK_WORDS


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list:
    words = text.split()
    if not words:
        return []
    if size <= overlap:
        raise ValueError("chunk size must be larger than overlap")
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def chunk_document(doc_id: str, title: str, text: str, source_type: str = "scifact",
                   is_poisoned: bool = False) -> list:
    """Return a list of dicts: id, text, metadata (the CHUNK table in the ER diagram)."""
    body = f"{title}. {text}" if title else text
    out = []
    for i, piece in enumerate(chunk_text(body)):
        out.append({
            "id": f"{doc_id}::{i}",
            "text": piece,
            "metadata": {
                "doc_id": str(doc_id),
                "chunk_idx": i,
                "source_type": source_type,
                "is_poisoned": bool(is_poisoned),
            },
        })
    return out
