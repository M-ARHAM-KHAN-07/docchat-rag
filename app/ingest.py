"""Ingestion: LOAD a file -> CHUNK the text -> EMBED + STORE in Chroma.

Run directly to ingest everything in data/:   python -m app.ingest
"""
from pathlib import Path

from pypdf import PdfReader

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, SUPPORTED_TYPES
from app.store import get_collection


# ---------- 1. LOAD ----------
def load_file(path: Path) -> list[tuple[str, int]]:
    """Return a list of (text, page_number). TXT/MD files count as one page."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]
    if suffix in (".txt", ".md"):
        return [(path.read_text(encoding="utf-8", errors="ignore"), 1)]
    raise ValueError(f"Unsupported file type: {suffix}")


# ---------- 2. CHUNK ----------
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~`size`-character pieces that overlap by `overlap` characters.
    We try to end each chunk at a paragraph, sentence or word boundary so chunks stay readable.
    """
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # look for a natural break in the second half of the window.
            # "\n#" comes first: cut BEFORE a markdown heading so a heading stays with its text.
            for sep in ("\n#", "\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + 1 if sep == "\n#" else cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---------- 3. EMBED + STORE ----------
def ingest_file(path: Path) -> int:
    """Ingest one file. Returns the number of chunks stored."""
    collection = get_collection()
    source = path.name

    # Re-ingesting a file replaces its old chunks instead of duplicating them.
    collection.delete(where={"source": source})

    ids, texts, metadatas = [], [], []
    for page_text, page in load_file(path):
        for i, chunk in enumerate(chunk_text(page_text)):
            ids.append(f"{source}-p{page}-c{i}")
            texts.append(chunk)
            metadatas.append({"source": source, "page": page, "chunk": i})

    if texts:
        # Chroma embeds the texts with MiniLM and stores vector + text + metadata together.
        collection.add(ids=ids, documents=texts, metadatas=metadatas)
    return len(texts)


def ingest_folder(folder: Path = DATA_DIR) -> dict[str, int]:
    results = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED_TYPES:
            results[path.name] = ingest_file(path)
    return results


if __name__ == "__main__":
    for name, n in ingest_folder().items():
        print(f"{name}: {n} chunks")
    print(f"Total chunks in store: {get_collection().count()}")
