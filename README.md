# 🧪 RAGLab — Self-Evaluating Hybrid RAG Engine

A retrieval-augmented generation system that **measures its own quality**.
It compares four retrieval pipelines on a synthetic, auto-labelled test set and grades
end-to-end answers with an LLM judge — so every design choice is backed by numbers.

Runs fully on a laptop: local embedding / BM25 / reranker models (ONNX, CPU), embedded
Qdrant, and the Gemini API free tier for generation.

## Features

| Area | What it does |
|---|---|
| Hybrid retrieval | Dense bi-encoder (`bge-small-en-v1.5`) + BM25 sparse vectors in one Qdrant collection |
| Fusion | Reciprocal Rank Fusion (rank-based, so BM25 and cosine scales don't clash) |
| Reranking | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores the top 20 fused candidates |
| Grounded generation | Gemini answers only from retrieved passages, with `[n]` citations and an explicit "I don't know" |
| Explainability | Per-passage scores for every stage (dense · bm25 · rrf · rerank) and per-stage latency |
| Synthetic test set | LLM writes one question per sampled chunk → each question has a known gold passage |
| Retrieval benchmark | Hit@5, MRR, p50/p95 latency for `bm25`, `dense`, `hybrid`, `hybrid+rerank` (local, no API cost) |
| LLM-as-judge | Faithfulness (no hallucination) and correctness of end-to-end answers |
| Resilience | Retry with backoff honouring the API's `retryDelay` for free-tier rate limits |

## Architecture

```
PDF/MD/TXT ─► paragraph-aware chunking ─┬─► dense embedding ─┐
                                        └─► BM25 sparse ─────┴─► Qdrant (named vectors)
Question ─► dense search ─┐
         └► BM25 search  ─┴─► RRF fusion (top 20) ─► cross-encoder rerank (top 5) ─► Gemini ─► answer + citations
Eval harness: synthetic questions ─► Hit@k · MRR · latency per pipeline ─► LLM judge
```

```
raglab/
  config.py      settings from .env
  ingest.py      loaders + chunking
  retrieval.py   Index: dense, BM25, hybrid (RRF), rerank, timing
  llm.py         Gemini REST client with retry/backoff
  rag.py         grounded prompt + citations
  evaluation.py  test-set generation, retrieval benchmark, LLM judge
app.py           Streamlit UI (Ask · Ingest · Evaluate · Architecture)
sample_docs/     fictional jewellery-wholesaler handbook (demo corpus)
```

## Run

```bash
cp .env.example .env        # paste your free key from https://aistudio.google.com/apikey
docker compose up --build   # first start downloads the 3 local models (~250 MB)
```

Open http://localhost:8501 → **📥 Ingest → Index sample docs** → ask questions.

Without Docker (Python 3.10–3.12):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Demo script (5 minutes)

1. **Ingest** — index the sample docs (≈20 chunks, each with a dense and a sparse vector).
2. **Ask**, pipeline `hybrid+rerank`:
   - *What is the restocking fee for returns?* → 5 % with citation.
   - *Is LG-RING-2041 lab-grown?* → exact product code: BM25 matters here.
   - *Can I pay later and still get a discount?* → no shared keywords with "2/10 Net 30": dense matters here.
   - *What is the CEO's phone number?* → "I don't know based on the documents" (no hallucination).
   - Open **Evidence** to show per-stage scores and latency.
3. Switch the pipeline to `bm25`, then `dense`, and ask the code question and the paraphrased
   question again — show how each single retriever fails on one of them.
4. **Evaluate** → ① generate 15 questions → ② run benchmark → show the table and chart.
5. ③ judge 5 answers → faithfulness and correctness scores.

## Design decisions (talking points)

- **Why hybrid?** Dense models are weak on exact identifiers (SKUs, codes, numbers); BM25 is weak
  on paraphrases. RRF combines ranks, which avoids normalising incompatible score scales.
- **Why a reranker?** A bi-encoder compares two independent vectors; a cross-encoder reads query
  and passage together, so it is more precise. It is too slow for the whole corpus, so it only
  re-scores the top 20 candidates — a classic two-stage retrieve-then-rerank design.
- **Why synthetic evaluation?** Hand-labelling is slow. Generating one question per chunk gives a
  gold passage for free, so retrieval can be scored with standard IR metrics on every change.
- **Why separate retrieval and answer metrics?** If the right passage is never retrieved, no prompt
  can fix the answer. Measuring Hit@k first tells you which stage to improve.
- **Cost / privacy** — embeddings, BM25 and reranking run locally; only the top-k passages are
  sent to the LLM. The provider sits behind one small client (`llm.py`), so it can be swapped.

## Known limitations and next steps

- Synthetic questions can be easier than real user questions → mix in a small human-written set.
- LLM-as-judge is itself an LLM → spot-check its grades; use a different model as judge.
- Next: query rewriting, metadata filters, semantic chunking, streaming responses, a CI job that
  fails a pull request when Hit@5 drops, and a multilingual embedding model for Thai/Burmese.
# RAGLab
