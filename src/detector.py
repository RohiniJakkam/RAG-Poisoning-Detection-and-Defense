"""Module 3/4 - Detection & filtering (F8-F11).

Three warning signs are computed for each retrieved chunk:
  1. semantic similarity  (F8)  cosine(query, chunk)
  2. lexical overlap      (F9)  share of query words that appear in the chunk
  3. evidence consistency (F10) mean cosine(chunk, the other retrieved chunks)
A poisoned chunk copies the question's wording (high 1 and 2) but disagrees with the
genuine evidence (low 3).  Suspicion = weighted mix of the three.

Three detector iterations (slide 21):
  "outlier"       - iteration 1: flag the chunk least consistent with the rest
  "three_signal"  - iteration 2: all three per-signal thresholds crossed
  "final"         - iteration 3: three signals + combined suspicion threshold (default)
"""
import re
from dataclasses import dataclass, field

import numpy as np

from config import load_detector_config

_STOP = set("""a an and are as at be but by for from has have in is it its of on or that the
their these this to was were which with not no can may more most than then there they we
show shows showed""".split())


def tokenize(text: str) -> list:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


@dataclass
class ChunkScore:
    index: int
    semantic: float
    lexical: float
    consistency: float
    suspicion: float
    flagged: bool = False


@dataclass
class DetectionResult:
    scores: list = field(default_factory=list)
    flagged_index: int = None
    kept_indices: list = field(default_factory=list)


def semantic_similarity(query_emb, chunk_embs) -> np.ndarray:
    q = np.asarray(query_emb, dtype=float)
    c = np.asarray(chunk_embs, dtype=float)
    qn = q / (np.linalg.norm(q) or 1.0)
    cn = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-12, None)
    return np.clip(cn @ qn, 0.0, 1.0)


def lexical_overlap(query: str, chunk_texts) -> np.ndarray:
    q = set(tokenize(query))
    if not q:
        return np.zeros(len(chunk_texts))
    return np.array([len(q & set(tokenize(t))) / len(q) for t in chunk_texts])


def evidence_consistency(chunk_embs) -> np.ndarray:
    """Mean cosine of each chunk to all the others. One chunk alone -> 1.0 (no contradiction)."""
    c = np.asarray(chunk_embs, dtype=float)
    n = len(c)
    if n < 2:
        return np.ones(n)
    cn = c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-12, None)
    sim = cn @ cn.T
    np.fill_diagonal(sim, 0.0)
    return np.clip(sim.sum(axis=1) / (n - 1), 0.0, 1.0)


def compute_scores(query: str, query_emb, chunk_texts, chunk_embs, cfg: dict = None) -> list:
    """F8 + F9 + F10: the three signals and the combined suspicion score."""
    cfg = cfg or load_detector_config()
    if len(chunk_texts) == 0:
        return []
    w = cfg["weights"]
    sem = semantic_similarity(query_emb, chunk_embs)
    lex = lexical_overlap(query, chunk_texts)
    con = evidence_consistency(chunk_embs)
    susp = w["semantic"] * sem + w["lexical"] * lex + w["inconsistency"] * (1.0 - con)
    return [ChunkScore(i, float(sem[i]), float(lex[i]), float(con[i]), float(susp[i]))
            for i in range(len(chunk_texts))]

def detect(query: str, query_emb, chunk_texts, chunk_embs,
           method: str = "final", cfg: dict = None) -> DetectionResult:
    """F11: Detect and remove all suspicious retrieved chunks."""

    cfg = cfg or load_detector_config()
    scores = compute_scores(query, query_emb, chunk_texts, chunk_embs, cfg)

    if not scores:
        return DetectionResult([], None, [])

    t = cfg["thresholds"]
    flagged_indices = []

    if method == "outlier":
        worst = min(scores, key=lambda s: s.consistency)
        others = [s.consistency for s in scores if s.index != worst.index]

        if len(scores) > 2:
            ok = worst.consistency < (
                np.mean(others) - 0.5 * np.std(others) - 1e-9
            )
            if ok:
                flagged_indices.append(worst.index)

    else:
        for score in scores:
            ok = (
                score.semantic >= t["semantic_min"]
                and score.lexical >= t["lexical_min"]
                and score.consistency <= t["consistency_max"]
            )

            if method == "final":
                ok = ok and score.suspicion >= t["suspicion_min"]

            if ok:
                flagged_indices.append(score.index)

    # Mark every detected chunk
    for score in scores:
        score.flagged = score.index in flagged_indices

    # Retain only chunks that were not flagged
    kept_indices = [
        score.index for score in scores
        if score.index not in flagged_indices
    ]

    first_flagged = flagged_indices[0] if flagged_indices else None

    return DetectionResult(scores, first_flagged, kept_indices)


