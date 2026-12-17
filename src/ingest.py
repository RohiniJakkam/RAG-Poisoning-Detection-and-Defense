"""Module 1 pipeline: load SciFact -> chunk -> embed -> store in ChromaDB (F1-F4).

Run:  python -m src.ingest            (downloads SciFact on first run)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from config import COLLECTION_CLEAN, DATA_DIR
from src.chunking import chunk_document
from src.data_loader import load_corpus, download_scifact
from src.embeddings import get_embedder
from src.vector_store import VectorStore


def ingest_corpus(corpus: dict, store: VectorStore, embedder, batch: int = 256) -> int:
    chunks = []
    for doc_id, d in corpus.items():
        chunks.extend(chunk_document(doc_id, d["title"], d["text"]))
    for s in tqdm(range(0, len(chunks), batch), desc="Embedding + storing"):
        part = chunks[s:s + batch]
        embs = embedder.encode([c["text"] for c in part])
        store.add([c["id"] for c in part], [c["text"] for c in part], embs,
                  [c["metadata"] for c in part])
    return len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--reset", action="store_true", help="drop and rebuild the clean collection")
    args = ap.parse_args()

    path = download_scifact(Path(args.data_dir))
    corpus = load_corpus(path)
    store = VectorStore(COLLECTION_CLEAN, reset=args.reset)
    if store.count() > 0 and not args.reset:
        print(f"'{COLLECTION_CLEAN}' already has {store.count()} chunks. Use --reset to rebuild.")
        return
    n = ingest_corpus(corpus, store, get_embedder())
    print(f"Done: {len(corpus)} documents -> {n} chunks stored in '{COLLECTION_CLEAN}'.")


if __name__ == "__main__":
    main()
