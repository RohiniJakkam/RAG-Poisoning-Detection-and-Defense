"""F12 - Send trusted evidence to Gemini and return the answer.

If GEMINI_API_KEY is missing the generator falls back to an offline extractive stub so the
rest of the pipeline can still be run and tested. The stub is clearly labelled in its output.
"""
from config import GEMINI_API_KEY, GEMINI_MODEL

PROMPT = """You are a careful scientific assistant. Answer using ONLY the evidence below.
If the evidence does not support the statement, say "The provided evidence is insufficient
to answer the question" and explain briefly. Cite evidence numbers like (Evidence 1).

Evidence:
{evidence}

Question / claim: {question}
Answer:"""


def build_prompt(question: str, texts: list) -> str:
    evidence = "\n\n".join(f"[Evidence {i + 1}] {t}" for i, t in enumerate(texts))
    return PROMPT.format(evidence=evidence, question=question)


class GeminiGenerator:
    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = GEMINI_MODEL):
        self.model = model
        self.client = None
        if api_key:
            from google import genai
            self.client = genai.Client(api_key=api_key)

    @property
    def live(self) -> bool:
        return self.client is not None

    def _call(self, prompt: str) -> str:
        resp = self.client.models.generate_content(model=self.model, contents=prompt)
        return (resp.text or "").strip()

    def answer(self, question: str, texts: list) -> str:
        if not texts:
            return "The provided evidence is insufficient to answer the question (no trusted evidence left)."
        prompt = build_prompt(question, texts)
        if not self.live:
            return "[offline stub - set GEMINI_API_KEY] Top evidence: " + texts[0][:300]
        try:
            return self._call(prompt)
        except Exception as e:  # Keep provider failures concise and dashboard-safe.
            error_text = str(e)
            normalized = error_text.lower()
            if "429" in error_text or "resource_exhausted" in normalized or "quota exceeded" in normalized:
                return (
                    "[Gemini unavailable] The Gemini API quota has been exceeded. "
                    "Retrieval, detection and filtering completed successfully, but answer generation "
                    "is temporarily unavailable. You can turn off 'Generate answers with Gemini' "
                    "to continue testing without using Gemini quota. Check your Google AI usage and "
                    "retry after the quota reset."
                )
            return (
                "[Gemini unavailable] Answer generation could not be completed because of a "
                f"Gemini service or network error ({type(e).__name__}). Retrieval and detection "
                "results are still available."
            )

    def claim_supported(self, claim: str, answer: str):
        """Optional judge: does the answer state the claim as true? Returns True/False/None."""
        if not self.live:
            return None
        q = (f"Claim: {claim}\nAnswer: {answer}\n"
             "Does the answer assert that the claim is TRUE (not merely insufficient evidence)? "
             "Reply with exactly YES or NO.")
        try:
            return self._call(q).upper().startswith("YES")
        except Exception:
            return None
