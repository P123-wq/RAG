"""
RAG demo — upload docs, index locally, ask questions with citations.
Run from project root: streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from rag.ingest import documents_to_chunks
from rag.llm import answer_with_context
from rag.store import add_chunks, chunk_count, clear_collection, query_similar

st.set_page_config(
    page_title="RAG Demo",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

PERSIST = Path(__file__).resolve().parent / ".chroma_data"
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_docs"


def init_state():
    if "indexed" not in st.session_state:
        st.session_state.indexed = False


init_state()

st.title("RAG demo")
st.caption(
    "Local embeddings (sentence-transformers) + Chroma. "
    "Optional: OpenAI or Ollama for natural-language answers."
)

with st.sidebar:
    st.subheader("Setup")
    st.markdown(
        """
1. **Index** documents (PDF or TXT) below.  
2. **Ask** questions; answers use retrieved passages.  
3. **Optional:** copy `.env.example` → `.env` and add `OPENAI_API_KEY` or run [Ollama](https://ollama.com).
        """
    )
    st.divider()
    n_results = st.slider("Chunks to retrieve", 3, 10, 5)
    st.metric("Chunks in index", chunk_count(PERSIST))
    if st.button("Clear index", type="secondary"):
        clear_collection(PERSIST)
        st.session_state.indexed = False
        st.success("Index cleared.")
        st.rerun()

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Documents")
    uploads = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Index uploaded files", type="primary", disabled=not uploads):
        tmp_root = Path(__file__).resolve().parent / ".upload_cache"
        tmp_root.mkdir(exist_ok=True)
        total = 0
        for f in uploads:
            dest = tmp_root / f.name
            dest.write_bytes(f.getvalue())
            chunks = documents_to_chunks(dest)
            total += add_chunks(PERSIST, chunks)
        st.session_state.indexed = total > 0
        st.success(f"Indexed {total} chunk(s) from {len(uploads)} file(s).")

    st.markdown("**Or load sample doc** (no upload needed)")
    if st.button("Index sample_docs/product_overview.txt"):
        sample = SAMPLE_DIR / "product_overview.txt"
        if not sample.exists():
            st.error("Sample file missing.")
        else:
            chunks = documents_to_chunks(sample)
            n = add_chunks(PERSIST, chunks)
            st.session_state.indexed = n > 0
            st.success(f"Indexed {n} chunk(s) from sample.")

with col_right:
    st.subheader("2. Ask")
    question = st.text_input(
        "Question",
        placeholder="e.g. What security features are mentioned?",
        label_visibility="collapsed",
    )
    ask = st.button("Answer", type="primary", disabled=not question.strip())

if ask and question.strip():
    hits = query_similar(PERSIST, question.strip(), n_results=n_results)
    if not hits:
        st.warning("Index is empty. Add documents first.")
    else:
        blocks = [h["text"] for h in hits]
        answer, mode = answer_with_context(question.strip(), blocks)
        st.markdown("### Answer")
        st.write(answer)
        st.caption(f"Generation mode: **{mode}**")

        with st.expander("Sources (retrieved chunks)", expanded=True):
            for i, h in enumerate(hits, start=1):
                src = h.get("metadata") or {}
                name = src.get("source", "?")
                st.markdown(f"**{i}.** `{name}`")
                st.text(h["text"][:2000] + ("…" if len(h["text"]) > 2000 else ""))
                st.divider()

st.markdown("---")
st.markdown(
    "**Architecture:** upload → chunk → `all-MiniLM-L6-v2` embeddings → Chroma "
    "(cosine) → top-k retrieval → optional LLM with grounded prompt."
)
