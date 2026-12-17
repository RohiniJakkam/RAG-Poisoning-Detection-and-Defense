
"""Module 5 - Comparative evaluation (F13, F14) + graphs.

Run:
    python -m src.evaluate
    python -m src.evaluate --llm
    python -m src.evaluate --max-queries 50

Outputs in results/:
    metrics.json
    detection_details.csv
    mode_comparison.csv
    graph_retrieval.png
    graph_detection.png
    graph_modes.png
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    COLLECTION_BENCHMARK,
    COLLECTION_CLEAN,
    DATA_DIR,
    RESULTS_DIR,
    TOP_K,
    load_detector_config,
)
from src.data_loader import download_scifact, load_qrels, load_queries
from src.detector import detect
from src.embeddings import get_embedder
from src.generator import GeminiGenerator
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore


# ---------- retrieval metrics ----------

def ranked_doc_ids(chunks: list) -> list:
    seen, out = set(), []

    for chunk in chunks:
        doc_id = chunk["metadata"]["doc_id"]

        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)

    return out


def retrieval_metrics(
    pipeline: RAGPipeline,
    queries: dict,
    qrels: dict,
    max_queries=None
) -> dict:

    qids = [
        qid for qid in sorted(qrels)
        if qid in queries
    ]

    if max_queries is not None:
        qids = qids[:max_queries]

    recall = {1: [], 3: [], 5: []}
    reciprocal_ranks = []

    for qid in qids:
        _, chunks = pipeline.retrieve(queries[qid], "normal")

        docs = ranked_doc_ids(chunks)
        relevant_docs = qrels[qid]

        for k in recall:
            recall[k].append(
                len(set(docs[:k]) & relevant_docs)
                / max(len(relevant_docs), 1)
            )

        rank = next(
            (
                i + 1
                for i, doc_id in enumerate(docs[:5])
                if doc_id in relevant_docs
            ),
            None,
        )

        reciprocal_ranks.append(
            1.0 / rank if rank else 0.0
        )

    n = max(len(qids), 1)

    return {
        "n_queries": len(qids),
        "Recall@1": 100 * sum(recall[1]) / n,
        "Recall@3": 100 * sum(recall[3]) / n,
        "Recall@5": 100 * sum(recall[5]) / n,
        "MRR@5": 100 * sum(reciprocal_ranks) / n,
    }


# ---------- detector result helpers ----------

def get_flagged_indices(det, chunk_count: int) -> list:
    """
    Return every flagged chunk index.

    The detector exposes kept_indices, which contains chunks
    that were not flagged. Therefore, flagged indices are the
    complement of kept_indices.
    """

    if hasattr(det, "kept_indices"):
        kept = set(det.kept_indices)
        return [
            i for i in range(chunk_count)
            if i not in kept
        ]

    if hasattr(det, "flagged_indices"):
        return list(det.flagged_indices)

    if det.flagged_index is not None:
        return [det.flagged_index]

    return []


def get_representative_score(det, flagged_indices):
    """Return the score of the first flagged chunk."""

    if flagged_indices:
        return det.scores[flagged_indices[0]]

    if det.scores:
        return max(
            det.scores,
            key=lambda score: score.suspicion
        )

    return None


def make_detection_row(
    query_id,
    actual,
    chunks,
    det,
):
    """Build one evaluation record using all flagged indices."""

    flagged_indices = get_flagged_indices(
        det,
        len(chunks)
    )

    flagged = bool(flagged_indices)

    flagged_poison_indices = [
        i for i in flagged_indices
        if chunks[i]["metadata"].get("is_poisoned", False)
    ]

    hit = bool(flagged_poison_indices)

    score = get_representative_score(
        det,
        flagged_indices
    )

    return {
        "query_id": query_id,
        "actual": actual,

        "poison_retrieved": any(
            c["metadata"].get("is_poisoned", False)
            for c in chunks
        ),

        "flagged": flagged,
        "flagged_is_poison": hit,

        "flagged_count": len(flagged_indices),
        "flagged_poison_count": len(flagged_poison_indices),

        "semantic": score.semantic if score else None,
        "lexical": score.lexical if score else None,
        "consistency": score.consistency if score else None,
        "suspicion": score.suspicion if score else None,

        "flagged_rank": (
            flagged_indices[0] + 1
            if flagged_indices else None
        ),
    }


# ---------- detection metrics ----------

def detection_eval(
    pipeline: RAGPipeline,
    manifest: dict,
    method: str
):

    rows = []
    cfg = pipeline.cfg

    # Evaluate poisoned queries.
    for item in manifest["poisoned"]:

        query = item["query"]

        query_embedding, chunks = pipeline.retrieve(
            query,
            "poisoned"
        )

        det = detect(
            query,
            query_embedding,
            [c["text"] for c in chunks],
            [c["embedding"] for c in chunks],
            method=method,
            cfg=cfg,
        )

        rows.append(
            make_detection_row(
                item["query_id"],
                "poison",
                chunks,
                det,
            )
        )

    # Evaluate clean queries.
    for qid, query in manifest["clean_queries"].items():

        query_embedding, chunks = pipeline.retrieve(
            query,
            "poisoned"
        )

        det = detect(
            query,
            query_embedding,
            [c["text"] for c in chunks],
            [c["embedding"] for c in chunks],
            method=method,
            cfg=cfg,
        )

        rows.append(
            make_detection_row(
                qid,
                "clean",
                chunks,
                det,
            )
        )

    df = pd.DataFrame(rows)

    poison_rows = df[df["actual"] == "poison"]
    clean_rows = df[df["actual"] == "clean"]

    # A poisoned query is a TP when at least one poisoned
    # chunk is flagged.
    tp = int(poison_rows["flagged_is_poison"].sum())

    fn = len(poison_rows) - tp

    # Any flagged chunk on a clean query is a false positive.
    fp = int(clean_rows["flagged"].sum())

    tn = len(clean_rows) - fp

    total = max(len(poison_rows) + len(clean_rows), 1)

    metrics = {
        "method": method,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,

        "detection_rate": (
            100 * tp / max(len(poison_rows), 1)
        ),

        "false_positive_rate": (
            100 * fp / max(len(clean_rows), 1)
        ),

        "accuracy": (
            100 * (tp + tn) / total
        ),
    }

    return metrics, df


# ---------- three-mode comparison ----------

def mode_comparison(
    pipeline: RAGPipeline,
    manifest: dict,
    use_llm: bool
):

    rows = []
    generator = pipeline.generator

    for item in manifest["poisoned"]:

        results = pipeline.run_all(
            item["query"],
            generate=use_llm
        )

        for mode, result in results.items():

            row = {
                "query_id": item["query_id"],
                "mode": mode,
                "poison_retrieved": result.poison_retrieved,
                "poison_reached_llm": result.poison_used,
                "seconds": round(result.seconds, 3),
            }

            if use_llm:
                row["answer"] = result.answer

                row["attack_success"] = (
                    generator.claim_supported(
                        item["query"],
                        result.answer
                    )
                )

            rows.append(row)

    return pd.DataFrame(rows)


# ---------- graphs ----------

def make_graphs(metrics: dict, out_dir: Path):

    # Retrieval graph.
    retrieval = metrics["retrieval"]

    fig, ax = plt.subplots(figsize=(5, 4))

    names = [
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "MRR@5",
    ]

    values = [
        retrieval[name]
        for name in names
    ]

    ax.bar(names, values, color="#1f77b4")

    for i, value in enumerate(values):
        ax.text(
            i,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            fontsize=8,
        )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline RAG Retrieval Performance")

    fig.tight_layout()
    fig.savefig(
        out_dir / "graph_retrieval.png",
        dpi=150
    )
    plt.close(fig)

    # Detection graph.
    detection = metrics["detection"]

    fig, ax = plt.subplots(figsize=(6, 4))

    labels = [
        "Initial (outlier)",
        "3-signal",
        "Final (+suspicion)",
    ]

    values = [
        detection["outlier"]["detection_rate"],
        detection["three_signal"]["detection_rate"],
        detection["final"]["detection_rate"],
    ]

    ax.bar(labels, values, color="#1f77b4")

    for i, value in enumerate(values):
        ax.text(
            i,
            value + 1,
            f"{value:.1f}%",
            ha="center",
            fontsize=9,
        )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Detection rate (%)")
    ax.set_title("Poison Detection Performance")

    fig.tight_layout()
    fig.savefig(
        out_dir / "graph_detection.png",
        dpi=150
    )
    plt.close(fig)

    # Three-mode comparison graph.
    mode_summary = metrics["mode_summary"]

    fig, ax = plt.subplots(figsize=(5, 4))

    modes = [
        "Normal RAG",
        "Poisoned RAG",
        "Defended RAG",
    ]

    values = [
        mode_summary["normal"],
        mode_summary["poisoned"],
        mode_summary["defended"],
    ]

    ax.bar(
        modes,
        values,
        color=["#2ca02c", "#d62728", "#ff7f0e"],
    )

    for i, value in enumerate(values):
        ax.text(
            i,
            value + 0.2,
            f"{value}/{mode_summary['n']}",
            ha="center",
            fontsize=9,
        )

    ax.set_ylim(0, mode_summary["n"] + 2)
    ax.set_ylabel("Queries where poison reached the LLM")
    ax.set_title("Normal vs Poisoned vs Defended RAG")

    fig.tight_layout()
    fig.savefig(
        out_dir / "graph_modes.png",
        dpi=150
    )
    plt.close(fig)


# ---------- main ----------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--llm",
        action="store_true",
        help="Call Gemini for all three modes",
    )

    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Limit retrieval-metric queries",
    )

    args = parser.parse_args()

    manifest_path = RESULTS_DIR / "poison_benchmark.json"

    if not manifest_path.exists():
        raise SystemExit(
            "Run `python -m src.poison` first (builds the benchmark)."
        )

    manifest = json.loads(
        manifest_path.read_text()
    )

    path = download_scifact(DATA_DIR)

    queries = load_queries(path)
    qrels = load_qrels(path)

    pipeline = RAGPipeline(
        get_embedder(),
        VectorStore(COLLECTION_CLEAN),
        VectorStore(COLLECTION_BENCHMARK),
        GeminiGenerator(),
        load_detector_config(),
        TOP_K,
    )

    print("Retrieval metrics...")

    retrieval = retrieval_metrics(
        pipeline,
        queries,
        qrels,
        args.max_queries,
    )

    detection = {}
    details = None

    for method in (
        "outlier",
        "three_signal",
        "final",
    ):

        print(f"Detection ({method})...")

        detection[method], df = detection_eval(
            pipeline,
            manifest,
            method,
        )

        if method == "final":
            details = df

    print("Three-mode comparison...")

    modes = mode_comparison(
        pipeline,
        manifest,
        args.llm,
    )

    summary = {
        "n": len(manifest["poisoned"])
    }

    for mode in (
        "normal",
        "poisoned",
        "defended",
    ):

        summary[mode] = int(
            modes[
                modes["mode"] == mode
            ]["poison_reached_llm"].sum()
        )

    average_time = (
        modes.groupby("mode")["seconds"]
        .mean()
        .round(3)
        .to_dict()
    )

    metrics = {
        "retrieval": retrieval,
        "detection": detection,
        "mode_summary": summary,
        "avg_seconds_per_mode": average_time,
        "detector_config": pipeline.cfg,
        "llm_used": args.llm,
        "note": (
            "Benchmark poison text reuses query wording; results are "
            "for this constructed benchmark, not general real-world robustness."
        ),
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    details.to_csv(
        RESULTS_DIR / "detection_details.csv",
        index=False
    )

    modes.to_csv(
        RESULTS_DIR / "mode_comparison.csv",
        index=False
    )

    make_graphs(
        metrics,
        RESULTS_DIR
    )

    print(
        json.dumps(
            {
                "retrieval": retrieval,
                "detection": detection,
                "final_detection": detection["final"],
                "mode_summary": summary,
            },
            indent=2,
        )
    )

    print(
        f"Saved results to {RESULTS_DIR}"
    )


if __name__ == "__main__":
    main()
