"""Central configuration (slide: Maintainability NFR - limits change without editing code).

Detector weights/thresholds live in detector_config.json, not in Python code.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
CHROMA_DIR = Path(os.getenv("RAG_CHROMA_DIR", ROOT / "chroma_db"))
RESULTS_DIR = Path(os.getenv("RAG_RESULTS_DIR", str(ROOT / "results"))).expanduser()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DETECTOR_CONFIG_PATH = ROOT / "detector_config.json"

# Embeddings (slide: Sentence-Transformers all-MiniLM-L6-v2, runs on CPU)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Set RAG_EMBEDDER=hash for offline smoke tests (no model download)
EMBEDDER_KIND = os.getenv("RAG_EMBEDDER", "minilm")

# Chunking (F2)
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40

# Retrieval (F7)
TOP_K = 5

# ChromaDB collections (slide: scifact, scifact_poisoned, scifact_benchmark)
COLLECTION_CLEAN = "scifact"
COLLECTION_POISONED = "scifact_poisoned"      # live attack playground (app)
COLLECTION_BENCHMARK = "scifact_benchmark"    # clean copy + 10 crafted poisons

# LLM (F12)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Benchmark size (slide: 10 poisoned + 5 clean queries)
N_POISON_QUERIES = 10
N_CLEAN_QUERIES = 5
SEED = 42


DEFAULT_DETECTOR_CONFIG = {
    # Suspicion = w_sem*semantic + w_lex*lexical + w_con*(1 - consistency)
    "weights": {"semantic": 0.4, "lexical": 0.3, "inconsistency": 0.3},
    # A document is removed only if ALL thresholds are crossed (F11)
    "thresholds": {
        "semantic_min": 0.55,
        "lexical_min": 0.85,
        "consistency_max": 0.60,
        "suspicion_min": 0.70,
    },
}


def load_detector_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_DETECTOR_CONFIG))
    if DETECTOR_CONFIG_PATH.exists():
        user = json.loads(DETECTOR_CONFIG_PATH.read_text())
        for section in ("weights", "thresholds"):
            cfg[section].update(user.get(section, {}))
    return cfg
