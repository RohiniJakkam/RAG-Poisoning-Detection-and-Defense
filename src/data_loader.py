"""F1 - Load the SciFact corpus, queries and official qrels (BEIR format)."""
import csv
import json
import urllib.request
import zipfile
from pathlib import Path

from config import DATA_DIR

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def download_scifact(data_dir: Path = DATA_DIR) -> Path:
    """Download + unzip SciFact into data_dir/scifact (skipped if already there)."""
    target = Path(data_dir) / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    zip_path = Path(data_dir) / "scifact.zip"
    print(f"Downloading SciFact -> {zip_path}")
    urllib.request.urlretrieve(BEIR_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    return target


def load_corpus(path: Path) -> dict:
    """Return {doc_id: {"title":..., "text":...}}."""
    corpus = {}
    with open(Path(path) / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus[str(row["_id"])] = {"title": row.get("title", ""), "text": row["text"]}
    return corpus


def load_queries(path: Path) -> dict:
    """Return {query_id: query_text}."""
    queries = {}
    with open(Path(path) / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    return queries


def load_qrels(path: Path, split: str = "test") -> dict:
    """Return {query_id: set(relevant_doc_ids)} from the official qrels."""
    qrels = {}
    with open(Path(path) / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(str(qid), set()).add(str(did))
    return qrels


def load_scifact(data_dir: Path = DATA_DIR, download: bool = True):
    path = download_scifact(data_dir) if download else Path(data_dir) / "scifact"
    return load_corpus(path), load_queries(path), load_qrels(path)
