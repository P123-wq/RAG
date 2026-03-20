# RAG demo (for stakeholders)

A small **retrieval-augmented generation** demo you can run locally and show on a screen: upload documents, index them with local embeddings, ask questions, and see **answers with cited sources**.

## What your lead will see

1. **Documents** — PDF or TXT uploaded (or one-click sample doc).
2. **Index** — Text is split into chunks, embedded with [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`), stored in [Chroma](https://www.trychroma.com/) on disk.
3. **Ask** — Your question is embedded; the closest chunks are retrieved; an optional LLM writes an answer **only from that context** (or you see retrieved excerpts if no LLM is configured).

No cloud is required for **indexing and retrieval**. Answers in natural language need either **OpenAI** (API key) or **Ollama** (local).

## Quick start

```bash
cd /path/to/project
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). Click **Index sample_docs/product_overview.txt**, then ask: *What security features are mentioned?*

## Optional: full LLM answers

- **OpenAI:** copy `.env.example` to `.env`, set `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`, default `gpt-4o-mini`).
- **Ollama:** install [Ollama](https://ollama.com), run `ollama pull llama3.2`, then start the app (defaults: `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.2`).

If neither is available, the app still runs and shows **retrieved excerpts** so the RAG pipeline is visible.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    U[Upload / files] --> C[Chunk text]
    C --> E[MiniLM embeddings]
  end
  E --> DB[(Chroma)]
  Q[User question] --> EQ[Embed question]
  EQ --> DB
  DB --> R[Top-k chunks]
  R --> L{LLM optional}
  L -->|OpenAI / Ollama| A[Answer]
  L -->|none| X[Show excerpts]
```

## Project layout

| Path | Role |
|------|------|
| `app.py` | Streamlit UI |
| `rag/ingest.py` | PDF/TXT loading + chunking |
| `rag/embeddings.py` | Embedding model |
| `rag/store.py` | Chroma persist + search |
| `rag/llm.py` | OpenAI → Ollama → excerpt fallback |
| `sample_docs/` | Demo document |

Persistent data: `.chroma_data/` (gitignored).

## Talking points for a project lead

- **Grounding:** Answers are constrained to retrieved passages (reduces hallucination in the demo story).
- **Observability:** UI shows **Sources** so you can audit what was retrieved.
- **Cost / privacy:** Embeddings and vectors stay local; only optional LLM calls leave the machine if you use OpenAI.
