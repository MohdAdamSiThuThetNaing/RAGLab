"""Grounded answer generation with numbered citations."""
import time

from . import llm
from .retrieval import Hit

SYSTEM = """You answer questions using ONLY the numbered context passages.
- Cite every fact with the passage number in square brackets, e.g. [2] or [1][3].
- If the passages do not contain the answer, reply exactly: "I don't know based on the documents."
- Do not use outside knowledge. Be concise. Reply in the language of the question."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i}] ({h.doc}, p.{h.page})\n{h.text}" for i, h in enumerate(hits, 1))
    return f"Context passages:\n\n{ctx}\n\nQuestion: {question}"


def answer(question: str, hits: list[Hit]) -> tuple[str, float]:
    """Returns (answer_text, generation_ms)."""
    if not hits:
        return "I don't know based on the documents.", 0.0
    t0 = time.perf_counter()
    text = llm.generate(build_prompt(question, hits), system=SYSTEM, temperature=0.1)
    return text.strip(), round((time.perf_counter() - t0) * 1000, 1)
