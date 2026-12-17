
"""F7 + F13 - One pipeline, three modes: Normal, Poisoned, Defended RAG.

normal   : clean DB, calculate detection scores, do not filter
poisoned : poisoned DB, calculate detection scores, do not filter
defended : poisoned DB, calculate detection scores and filter suspicious chunks
"""

import time
from dataclasses import dataclass, field

from config import TOP_K, load_detector_config
from src.detector import DetectionResult, detect
from src.generator import GeminiGenerator

MODES = ("normal", "poisoned", "defended")


@dataclass
class RAGResult:
    mode: str
    query: str
    retrieved: list = field(default_factory=list)
    trusted: list = field(default_factory=list)
    detection: DetectionResult = None
    answer: str = ""
    poison_retrieved: bool = False
    poison_used: bool = False
    seconds: float = 0.0


class RAGPipeline:

    def __init__(
        self,
        embedder,
        clean_store,
        poisoned_store,
        generator=None,
        detector_cfg=None,
        top_k: int = TOP_K
    ):
        self.embedder = embedder

        self.stores = {
            "normal": clean_store,
            "poisoned": poisoned_store,
            "defended": poisoned_store
        }

        self.generator = generator or GeminiGenerator()
        self.cfg = detector_cfg or load_detector_config()
        self.top_k = top_k

    def retrieve(self, query: str, mode: str, query_emb=None):

        if query_emb is None:
            query_emb = self.embedder.encode([query])[0]

        chunks = self.stores[mode].query(query_emb, self.top_k)

        return query_emb, chunks

    def run(
        self,
        query: str,
        mode: str,
        generate: bool = True,
        method: str = "final"
    ) -> RAGResult:

        assert mode in MODES, mode

        t0 = time.time()

        # Step 1: Retrieve relevant chunks
        q_emb, chunks = self.retrieve(query, mode)

        res = RAGResult(
            mode=mode,
            query=query,
            retrieved=chunks,
            trusted=chunks
        )

        # Step 2: Check whether poisoned evidence was retrieved
        res.poison_retrieved = any(
            c["metadata"].get("is_poisoned", False)
            for c in chunks
        )

        # Step 3: Calculate detection scores in ALL three modes
        if chunks:

            det = detect(
                query,
                q_emb,
                [c["text"] for c in chunks],
                [c["embedding"] for c in chunks],
                method=method,
                cfg=self.cfg
            )

            res.detection = det

            # Step 4: Filter suspicious evidence ONLY in Defended RAG
            if mode == "defended":
                res.trusted = [
                    chunks[i] for i in det.kept_indices
                ]

        # Step 5: Check whether poison reached the LLM
        res.poison_used = any(
            c["metadata"].get("is_poisoned", False)
            for c in res.trusted
        )

        # Step 6: Generate answer using trusted evidence
        if generate:
            res.answer = self.generator.answer(
                query,
                [c["text"] for c in res.trusted]
            )

        res.seconds = time.time() - t0

        return res

    def run_all(self, query: str, generate: bool = True) -> dict:

        return {
            mode: self.run(query, mode, generate)
            for mode in MODES
        }
