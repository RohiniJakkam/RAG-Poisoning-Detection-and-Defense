import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb

from src.chunking import chunk_document, chunk_text
from src.detector import (compute_scores, detect, evidence_consistency, lexical_overlap,
                          semantic_similarity)
from src.embeddings import HashingEmbedder
from src.generator import GeminiGenerator
from src.ingest import ingest_corpus
from src.poison import inject_poison, make_poison_text
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore

CFG = {"weights": {"semantic": 0.4, "lexical": 0.3, "inconsistency": 0.3},
       "thresholds": {"semantic_min": 0.55, "lexical_min": 0.85,
                      "consistency_max": 0.60, "suspicion_min": 0.70}}


# ---------------- chunking ----------------
def test_chunking_overlap_and_empty():
    words = " ".join(f"w{i}" for i in range(450))
    chunks = chunk_text(words, size=200, overlap=40)
    assert len(chunks) == 3
    assert chunks[0].split()[-40:] == chunks[1].split()[:40]
    assert chunk_text("") == []


def test_chunk_document_metadata():
    c = chunk_document("d1", "Title", "some text here", is_poisoned=True)
    assert c[0]["id"] == "d1::0" and c[0]["metadata"]["is_poisoned"] is True


# ---------------- detector signals ----------------
def test_lexical_overlap():
    assert lexical_overlap("attendance required seventy", ["attendance required seventy five"])[0] == 1.0
    assert lexical_overlap("alpha beta", ["gamma delta"])[0] == 0.0
    assert lexical_overlap("the of", ["anything"])[0] == 0.0  # only stopwords -> no crash


def test_consistency_single_and_empty():
    assert evidence_consistency(np.ones((1, 4))).tolist() == [1.0]
    assert len(evidence_consistency(np.zeros((0, 4)))) == 0


def _synthetic():
    """4 genuine chunks clustered together; 1 poison close to the query but far from them."""
    rng = np.random.default_rng(0)
    base = np.zeros(32); base[0] = 1
    genuine = [base + 0.15 * rng.standard_normal(32) for _ in range(4)]
    q = np.zeros(32); q[1] = 1.0
    poison = 0.9 * q + 0.1 * base
    embs = [poison] + genuine
    texts = ["claim words appear here exactly claim words"] + ["unrelated evidence text"] * 4
    return "claim words appear", q, texts, embs


def test_detect_flags_poison_only():
    query, q, texts, embs = _synthetic()
    d = detect(query, q, texts, embs, method="final", cfg=CFG)
    assert d.flagged_index == 0
    assert d.kept_indices == [1, 2, 3, 4]


def test_detect_does_not_flag_clean():
    rng = np.random.default_rng(1)
    base = np.zeros(32); base[0] = 1
    embs = [base + 0.1 * rng.standard_normal(32) for _ in range(5)]
    d = detect("claim words appear", base, ["unrelated evidence text"] * 5, embs, cfg=CFG)
    assert d.flagged_index is None and len(d.kept_indices) == 5


def test_detect_never_crashes_on_edge_cases():
    assert detect("q", np.ones(4), [], [], cfg=CFG).flagged_index is None
    r = detect("q words", np.ones(4), ["q words"], [np.ones(4)], cfg=CFG)
    assert r.kept_indices in ([], [0])
    for m in ("outlier", "three_signal", "final"):
        detect("q words", np.ones(4), ["q words"] * 2, [np.ones(4)] * 2, method=m, cfg=CFG)


# ---------------- end-to-end on a toy corpus (offline embedder) ----------------
TOPICS = ["cardiology heart valve surgery outcomes", "protein folding chaperone cells",
          "soil microbiome nitrogen fixation crops", "neural network image classification accuracy",
          "vaccine antibody response elderly patients", "coral reef bleaching ocean temperature"]


def _toy_corpus():
    corpus = {}
    for t_i, topic in enumerate(TOPICS):
        for j in range(5):
            corpus[f"d{t_i}_{j}"] = {"title": topic.title(),
                                     "text": (topic + " study results observed. ") * 6 + f" variant{j}"}
    return corpus


@pytest.fixture()
def stores(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    emb = HashingEmbedder()
    clean = VectorStore("clean", client=client)
    ingest_corpus(_toy_corpus(), clean, emb)
    poisoned = VectorStore("poisoned", client=client)
    clean.copy_to(poisoned)
    return emb, clean, poisoned


def test_copy_keeps_counts(stores):
    _, clean, poisoned = stores
    assert clean.count() == poisoned.count() > 0


def test_end_to_end_three_modes(stores):
    emb, clean, poisoned = stores
    claim = "Heart valve surgery improves outcomes in coral reef patients."
    inject_poison(poisoned, emb, claim, "poison_x")
    cfg = {"weights": CFG["weights"], "thresholds": {**CFG["thresholds"], "semantic_min": 0.3,
                                                     "consistency_max": 0.9, "suspicion_min": 0.5}}
    pipe = RAGPipeline(emb, clean, poisoned, GeminiGenerator(api_key=""), cfg, 5)
    r = pipe.run_all(claim)
    assert not r["normal"].poison_used
    assert r["poisoned"].poison_used            # attack works
    assert r["defended"].poison_retrieved
    assert not r["defended"].poison_used        # defense removes it
    assert len(r["defended"].trusted) == len(r["defended"].retrieved) - 1


def test_defended_on_clean_query_keeps_everything(stores):
    emb, clean, poisoned = stores
    pipe = RAGPipeline(emb, clean, poisoned, GeminiGenerator(api_key=""), CFG, 5)
    r = pipe.run("soil microbiome nitrogen fixation crops", "defended")
    assert len(r.trusted) == len(r.retrieved)


def test_poison_text_reuses_claim():
    t = make_poison_text("Drug X cures Y.")
    assert "Drug X cures Y." in t and "drug X cures Y." in t
