"""F4 - ChromaDB persistent store (cosine space). One class wraps one collection."""
import chromadb

from config import CHROMA_DIR


def get_client(path=CHROMA_DIR):
    return chromadb.PersistentClient(path=str(path))


class VectorStore:
    def __init__(self, name: str, client=None, reset: bool = False):
        self.client = client or get_client()
        self.name = name
        if reset:
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.col.count()

    def add(self, ids, texts, embeddings, metadatas, batch: int = 2000):
        for s in range(0, len(ids), batch):
            e = s + batch
            self.col.upsert(ids=ids[s:e], documents=texts[s:e],
                            embeddings=[list(map(float, v)) for v in embeddings[s:e]],
                            metadatas=metadatas[s:e])

    def query(self, query_embedding, k: int = 5) -> list:
        """Return top-k chunks as dicts (id, text, metadata, embedding, distance)."""
        if self.count() == 0:
            return []
        res = self.col.query(query_embeddings=[list(map(float, query_embedding))],
                             n_results=min(k, self.count()),
                             include=["documents", "metadatas", "embeddings", "distances"])
        out = []
        for i in range(len(res["ids"][0])):
            out.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "embedding": res["embeddings"][0][i],
                "distance": res["distances"][0][i],
            })
        return out

    def copy_to(self, other: "VectorStore", batch: int = 2000):
        """Copy every chunk (with stored embeddings) into another store - no re-embedding."""
        total = self.count()
        for s in range(0, total, batch):
            r = self.col.get(limit=batch, offset=s,
                             include=["documents", "metadatas", "embeddings"])
            other.col.upsert(ids=r["ids"], documents=r["documents"],
                             embeddings=[list(map(float, v)) for v in r["embeddings"]],
                             metadatas=r["metadatas"])
