"""RAGLab — Self-Evaluating Hybrid RAG Engine (Streamlit UI)."""
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from raglab import evaluation, rag
from raglab.config import settings
from raglab.ingest import chunk_files
from raglab.llm import LLMError
from raglab.retrieval import MODES, Index

st.set_page_config(page_title="RAGLab", page_icon="🧪", layout="wide")


@st.cache_resource(show_spinner="Loading embedding, BM25 and reranker models…")
def get_index() -> Index:
    idx = Index()
    idx.warmup()
    return idx


index = get_index()
UPLOAD_DIR = Path(settings.data_dir) / "uploads"
SAMPLE_DIR = Path("sample_docs")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧪 RAGLab")
    st.caption("Self-evaluating hybrid RAG engine")
    st.metric("Indexed chunks", index.count())
    mode = st.selectbox("Retrieval pipeline", MODES, index=MODES.index("hybrid+rerank"))
    top_k = st.slider("Top-k passages", 1, 10, 5)
    st.divider()
    st.markdown(
        f"**LLM** `{settings.gemini_model}`  \n"
        f"**Dense** `{settings.dense_model}`  \n"
        f"**Sparse** `{settings.sparse_model}`  \n"
        f"**Reranker** `{settings.rerank_model}`  \n"
        f"**Vector DB** Qdrant (embedded)"
    )
    if not settings.gemini_api_key:
        st.error("GEMINI_API_KEY missing — set it in .env")

tab_chat, tab_ingest, tab_eval, tab_arch = st.tabs(
    ["💬 Ask", "📥 Ingest", "📊 Evaluate", "🏗️ Architecture"])

# ---------------------------------------------------------------- ingest
with tab_ingest:
    st.subheader("Build the knowledge base")
    c1, c2, c3 = st.columns(3)
    if c1.button("Index sample docs", type="primary", width="stretch"):
        paths = sorted(SAMPLE_DIR.glob("*"))
        t0 = time.perf_counter()
        chunks = chunk_files(paths)
        index.add(chunks)
        st.success(f"Indexed {len(chunks)} chunks from {len(paths)} files "
                   f"in {time.perf_counter() - t0:.1f}s")
    if c3.button("Reset index", width="stretch"):
        index.reset()
        st.warning("Index cleared")

    files = st.file_uploader("Or upload your own PDF / Markdown / TXT",
                             type=["pdf", "md", "txt"], accept_multiple_files=True)
    if files and st.button("Index uploaded files"):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in files:
            p = UPLOAD_DIR / f.name
            p.write_bytes(f.getvalue())
            paths.append(p)
        t0 = time.perf_counter()
        chunks = chunk_files(paths)
        index.add(chunks)
        st.success(f"Indexed {len(chunks)} chunks in {time.perf_counter() - t0:.1f}s")

    st.caption(f"Chunking: {settings.chunk_size} chars, {settings.chunk_overlap} overlap, "
               "paragraph-aware. Each chunk gets a dense vector and a BM25 sparse vector.")

# ---------------------------------------------------------------- chat
with tab_chat:
    st.subheader("Ask your documents")
    st.caption("Try: *What is the restocking fee for returns?* · *Is LG-RING-2041 lab-grown?* · "
               "*Can I pay later and still get a discount?* · *ทองคำ 96.5% คืออะไร*")
    if "history" not in st.session_state:
        st.session_state.history = []

    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    question = st.chat_input("Ask a question…")
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if index.count() == 0:
                st.warning("Index is empty — go to 📥 Ingest first.")
            else:
                hits, timings = index.retrieve(question, mode=mode, k=top_k)
                try:
                    with st.spinner("Generating grounded answer…"):
                        ans, gen_ms = rag.answer(question, hits)
                except LLMError as e:
                    ans, gen_ms = f"⚠️ {e}", 0.0
                st.markdown(ans)
                st.session_state.history.append({"role": "assistant", "content": ans})

                cols = st.columns(4)
                cols[0].metric("Retrieve", f"{timings.get('retrieve_ms', 0):.0f} ms")
                cols[1].metric("Rerank", f"{timings.get('rerank_ms', 0):.0f} ms")
                cols[2].metric("Generate", f"{gen_ms:.0f} ms")
                cols[3].metric("Pipeline", mode)

                with st.expander(f"🔎 Evidence — {len(hits)} passages and per-stage scores"):
                    for i, h in enumerate(hits, 1):
                        score_str = " · ".join(f"{k} `{v}`" for k, v in h.scores.items())
                        st.markdown(f"**[{i}] {h.doc} — p.{h.page}**  \n{score_str}")
                        st.code(h.text[:700], language=None)

# ---------------------------------------------------------------- evaluate
with tab_eval:
    st.subheader("Measure it — don't guess")
    st.markdown(
        "1. **Synthetic test set** — the LLM writes one question per sampled chunk, so each "
        "question has a known gold passage.  \n"
        "2. **Retrieval benchmark** — Hit@5, MRR and latency for all 4 pipelines (runs locally, "
        "no API cost).  \n"
        "3. **LLM-as-judge** — faithfulness and correctness of end-to-end answers.")

    testset = evaluation.load_testset()
    c1, c2 = st.columns([1, 3])
    n_q = c1.number_input("Questions", 5, 60, 15, step=5)
    if c1.button("① Generate test set", width="stretch"):
        bar = st.progress(0.0, "Generating questions…")
        try:
            testset = evaluation.generate_testset(index, n=int(n_q), progress=bar.progress)
            st.success(f"{len(testset)} questions saved to {evaluation.TESTSET_PATH}")
        except LLMError as e:
            st.error(str(e))
    if testset:
        c2.dataframe(pd.DataFrame(testset)[["question", "answer", "doc"]],
                     height=220, width="stretch")

    st.divider()
    if st.button("② Run retrieval benchmark", type="primary", disabled=not testset):
        bar = st.progress(0.0, "Benchmarking…")
        summary, detail = evaluation.benchmark_retrieval(index, testset, k=5,
                                                          progress=bar.progress)
        st.session_state.bench = (summary, detail)

    if "bench" in st.session_state:
        summary, detail = st.session_state.bench
        best = summary.sort_values(["Hit@5", "MRR"], ascending=False).iloc[0]
        st.success(f"Best pipeline: **{best['mode']}** — Hit@5 {best['Hit@5']:.0%}, "
                   f"MRR {best['MRR']:.3f}")
        st.dataframe(summary, width="stretch", hide_index=True)
        st.bar_chart(summary.set_index("mode")[["Hit@5", "MRR"]], stack=False)
        with st.expander("Questions each pipeline missed"):
            missed = detail[~detail["hit"]][["mode", "question"]]
            st.dataframe(missed, width="stretch", hide_index=True)

    st.divider()
    n_j = st.number_input("Answers to judge (each uses 2 LLM calls)", 3, 20, 5)
    if st.button("③ Judge end-to-end answers", disabled=not testset):
        bar = st.progress(0.0, "Answering and grading…")
        try:
            jdf = evaluation.judge_answers(index, testset, n=int(n_j), progress=bar.progress)
            s = evaluation.judge_summary(jdf)
            cols = st.columns(3)
            cols[0].metric("Faithfulness", f"{s['Faithfulness']:.0%}" if s["Faithfulness"] is not None else "—")
            cols[1].metric("Correctness", f"{s['Answer correctness']:.0%}" if s["Answer correctness"] is not None else "—")
            cols[2].metric("Median generation", f"{s['Median generation (ms)']:.0f} ms" if s["Median generation (ms)"] is not None else "—")
            st.dataframe(jdf, width="stretch", hide_index=True)
        except LLMError as e:
            st.error(str(e))

# ---------------------------------------------------------------- architecture
with tab_arch:
    st.subheader("How it works")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f4f8", fontname="Helvetica"];
      Docs [label="PDF / MD / TXT"]; Chunk [label="Paragraph-aware\\nchunking"];
      Dense [label="Dense embedding\\nbge-small"]; Sparse [label="BM25 sparse\\nvector"];
      Q [label="Qdrant\\n(named dense + sparse)"];
      Query [label="Question", fillcolor="#e8f0fe"];
      RRF [label="Reciprocal Rank\\nFusion"]; Rerank [label="Cross-encoder\\nreranker"];
      LLM [label="Gemini\\ngrounded answer\\n+ citations", fillcolor="#e6f4ea"];
      Eval [label="Eval harness\\nHit@k · MRR · judge", fillcolor="#fef7e0"];
      Docs -> Chunk -> Dense -> Q; Chunk -> Sparse -> Q;
      Query -> Q [label="dense + bm25"]; Q -> RRF -> Rerank -> LLM;
      Eval -> Query [style=dashed, label="synthetic questions"];
    }""")
