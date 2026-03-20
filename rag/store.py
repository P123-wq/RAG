import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings

from rag.embeddings import embed_texts

COLLECTION_NAME = "rag_demo_docs"


def _client(persist_dir: Path):
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(persist_dir: Path):
    client = _client(persist_dir)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def clear_collection(persist_dir: Path) -> None:
    client = _client(persist_dir)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def add_chunks(
    persist_dir: Path,
    chunks: list[tuple[str, dict]],
) -> int:
    if not chunks:
        return 0
    col = get_collection(persist_dir)
    texts = [c[0] for c in chunks]
    metadatas = []
    for _, meta in chunks:
        # Chroma metadata values must be str, int, float, or bool
        flat = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                flat[k] = v
            else:
                flat[k] = str(v)
        metadatas.append(flat)
    ids = [str(uuid.uuid4()) for _ in texts]
    embeddings = embed_texts(texts)
    col.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    return len(ids)


def chunk_count(persist_dir: Path) -> int:
    try:
        return get_collection(persist_dir).count()
    except Exception:
        return 0


def query_similar(
    persist_dir: Path,
    question: str,
    n_results: int = 5,
) -> list[dict]:
    col = get_collection(persist_dir)
    count = col.count()
    if count == 0:
        return []
    k = min(n_results, count)
    q_emb = embed_texts([question])[0]
    res = col.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    out = []
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    dists = res["distances"][0] if res["distances"] else []
    for i in range(len(docs)):
        out.append(
            {
                "text": docs[i],
                "metadata": metas[i] if i < len(metas) else {},
                "distance": dists[i] if i < len(dists) else None,
            }
        )
    return out
