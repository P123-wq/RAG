from pathlib import Path

from pypdf import PdfReader

from rag.text_splitter import chunk_text


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            parts.append(t)
    return "\n\n".join(parts)


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in (".txt", ".md"):
        return read_txt(path)
    raise ValueError(f"Unsupported type: {suffix}")


def documents_to_chunks(
    path: Path,
    *,
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[tuple[str, dict]]:
    raw = load_document(path)
    pieces = chunk_text(raw, chunk_size=chunk_size, overlap=overlap)
    meta_base = {"source": path.name, "path": str(path)}
    return [(p, {**meta_base, "chunk_index": i}) for i, p in enumerate(pieces)]
