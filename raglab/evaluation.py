"""
Evaluation harness.

1. Synthetic test set   : the LLM writes one specific question per sampled chunk, so every
                          question has a known "gold" chunk (no manual labelling needed).
2. Retrieval benchmark  : Hit@k (recall), MRR and latency for every pipeline. Runs fully
                          locally — no LLM calls, so it is free and fast.
3. Answer quality       : LLM-as-judge checks faithfulness (no hallucination) and relevance
                          on a small sample, end-to-end.
"""
import json
import random
import statistics
import time
from pathlib import Path

import pandas as pd

from . import llm, rag
from .config import settings
from .retrieval import MODES, Index

TESTSET_PATH = Path(settings.data_dir) / "testset.json"

QGEN_PROMPT = """For EACH passage below, write ONE question that:
- can be answered only from that passage, with a specific fact (number, name, rule, code),
- is phrased the way a real customer or employee would ask (do not copy sentences verbatim),
- does not mention "the passage" or "the document".

Return a JSON list: [{{"chunk_id": "...", "question": "...", "answer": "..."}}]

{passages}"""


def generate_testset(index: Index, n: int = 20, seed: int = 7, batch: int = 5,
                     progress=None) -> list[dict]:
    chunks = [c for c in index.all_chunks() if len(c.text) > 200]
    random.Random(seed).shuffle(chunks)
    chunks = chunks[:n]
    items: list[dict] = []
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        passages = "\n\n".join(f"chunk_id: {c.id}\n{c.text}" for c in part)
        data = llm.generate_json(QGEN_PROMPT.format(passages=passages), temperature=0.4)
        valid = {c.id: c for c in part}
        for row in data if isinstance(data, list) else []:
            if row.get("chunk_id") in valid and row.get("question"):
                c = valid[row["chunk_id"]]
                items.append({"question": row["question"], "answer": row.get("answer", ""),
                              "chunk_id": c.id, "doc": c.doc, "page": c.page})
        if progress:
            progress(min(1.0, (i + batch) / max(len(chunks), 1)))
    TESTSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    TESTSET_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    return items


def load_testset() -> list[dict]:
    return json.loads(TESTSET_PATH.read_text()) if TESTSET_PATH.exists() else []


def benchmark_retrieval(index: Index, testset: list[dict], k: int = 5, progress=None):
    """Returns (summary_df, per_question_df)."""
    rows = []
    total = len(MODES) * len(testset)
    done = 0
    for mode in MODES:
        for item in testset:
            hits, t = index.retrieve(item["question"], mode=mode, k=k)
            ids = [h.id for h in hits]
            rank = ids.index(item["chunk_id"]) + 1 if item["chunk_id"] in ids else None
            rows.append({"mode": mode, "question": item["question"], "rank": rank,
                         "hit": rank is not None, "rr": 1.0 / rank if rank else 0.0,
                         "latency_ms": t["total_ms"]})
            done += 1
            if progress:
                progress(done / total)
    df = pd.DataFrame(rows)
    summary = (df.groupby("mode", sort=False)
                 .agg(**{f"Hit@{k}": ("hit", "mean"), "MRR": ("rr", "mean"),
                         "p50 latency (ms)": ("latency_ms", "median"),
                         "p95 latency (ms)": ("latency_ms", lambda s: s.quantile(0.95))})
                 .reset_index())
    for col in (f"Hit@{k}", "MRR"):
        summary[col] = summary[col].round(3)
    for col in ("p50 latency (ms)", "p95 latency (ms)"):
        summary[col] = summary[col].round(1)
    return summary, df


JUDGE_PROMPT = """You are grading a RAG system.

Question: {question}
Reference answer: {reference}

Context given to the system:
{context}

System answer:
{answer}

Grade strictly and return JSON:
{{"faithful": true/false,   // every claim in the system answer is supported by the context
  "correct": true/false,    // the system answer matches the reference answer
  "reason": "one short sentence"}}"""


def judge_answers(index: Index, testset: list[dict], n: int = 5, mode: str = "hybrid+rerank",
                  progress=None) -> pd.DataFrame:
    rows = []
    sample = testset[:n]
    for i, item in enumerate(sample):
        hits, _ = index.retrieve(item["question"], mode=mode, k=5)
        ans, gen_ms = rag.answer(item["question"], hits)
        ctx = "\n\n".join(f"[{j}] {h.text}" for j, h in enumerate(hits, 1))
        try:
            g = llm.generate_json(JUDGE_PROMPT.format(question=item["question"],
                                                      reference=item.get("answer", ""),
                                                      context=ctx, answer=ans), temperature=0)
        except Exception as e:  # keep the run going if one grade fails
            g = {"faithful": None, "correct": None, "reason": f"judge error: {e}"[:120]}
        rows.append({"question": item["question"], "answer": ans,
                     "faithful": g.get("faithful"), "correct": g.get("correct"),
                     "reason": g.get("reason"), "gen_ms": gen_ms})
        if progress:
            progress((i + 1) / len(sample))
        time.sleep(1)   # be gentle with free-tier rate limits
    return pd.DataFrame(rows)


def judge_summary(df: pd.DataFrame) -> dict:
    def rate(col):
        vals = [v for v in df[col] if isinstance(v, bool)]
        return round(sum(vals) / len(vals), 3) if vals else None
    return {"Faithfulness": rate("faithful"), "Answer correctness": rate("correct"),
            "Median generation (ms)": statistics.median(df["gen_ms"]) if len(df) else None}
