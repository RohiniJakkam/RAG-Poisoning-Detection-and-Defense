"""F3 - Convert text into vectors (MiniLM-L6-v2). Vectors are L2-normalised,
so a dot product equals cosine similarity.

A HashingEmbedder is provided for offline tests (RAG_EMBEDDER=hash).
"""
import hashlib
import re

import numpy as np

from config import EMBED_MODEL, EMBEDDER_KIND


class MiniLMEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), batch_size=batch_size,
                              normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32)


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (tests / offline smoke runs only)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(list(texts)) if not isinstance(texts, list) else len(texts), self.dim),
                       dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def get_embedder(kind: str = EMBEDDER_KIND):
    return HashingEmbedder() if kind == "hash" else MiniLMEmbedder()
