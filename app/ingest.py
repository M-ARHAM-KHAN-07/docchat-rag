"""Ingestion: LOAD a file -> CHUNK the text -> EMBED + STORE in Chroma.

Sync data/ with the vector store (only changed files are re-indexed):
    python -m app.ingest
Rebuild everything from scratch:
    python -m app.ingest --all
"""
import hashlib
import sys
from pathlib import Path

from pypdf import PdfReader

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, SUPPORTED_TYPES
from app.store import get_collection

# ---------- OCR (optional) ----------
# Scanned PDFs are pictures of text: pypdf finds no text in them. If the optional
# package rapidocr_onnxruntime is installed, we read the text out of the images instead.
_ocr_engine = None


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr_page(page) -> str:
    global _ocr_engine
    if not ocr_available():
        return ""
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    lines = []
    for image in page.images:
        result, _ = _ocr_engine(image.data)  # result: [[box, text, confidence], ...]
        lines += [text for _, text, _ in (result or [])]
    return "\n".join(lines)


# ---------- 1. LOAD ----------
def load_file(path: Path) -> list[tuple[str, int]]:
    """Return a list of (text, page_number). TXT/MD files count as one page."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = []
        for i, page in enumerate(PdfReader(str(path)).pages):
            text = page.extract_text() or ""
            if len(text.strip()) < 20 and page.images:  # no real text layer -> probably scanned
                text = _ocr_page(page) or text
            pages.append((text, i + 1))
        return pages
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
def file_hash(path: Path) -> str:
    """A fingerprint of the file's content. If the file changes, the fingerprint changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def ingest_file(path: Path) -> int:
    """Ingest one file. Returns the number of chunks stored."""
    collection = get_collection()
    source = path.name
    fingerprint = file_hash(path)

    # Re-ingesting a file replaces its old chunks instead of duplicating them.
    collection.delete(where={"source": source})

    ids, texts, metadatas = [], [], []
    for page_text, page in load_file(path):
        for i, chunk in enumerate(chunk_text(page_text)):
            ids.append(f"{source}-p{page}-c{i}")
            texts.append(chunk)
            metadatas.append({"source": source, "page": page, "chunk": i, "file_hash": fingerprint})

    if texts:
        # Chroma embeds the texts with MiniLM and stores vector + text + metadata together.
        collection.add(ids=ids, documents=texts, metadatas=metadatas)
    return len(texts)


def sync_folder(folder: Path = DATA_DIR) -> dict[str, list[str]]:
    """Bring the vector store in line with the files in data/:
    new file -> ingest, changed file -> re-ingest, deleted file -> remove its chunks,
    unchanged file -> skip (no re-embedding)."""
    collection = get_collection()
    stored = {m["source"]: m.get("file_hash") for m in collection.get(include=["metadatas"])["metadatas"]}
    on_disk = {p.name: p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED_TYPES}

    report = {"added": [], "updated": [], "removed": [], "unchanged": [], "no_text": []}
    for name, path in on_disk.items():
        if name in stored and stored[name] == file_hash(path):
            report["unchanged"].append(name)
            continue
        n_chunks = ingest_file(path)
        if n_chunks == 0:
            report["no_text"].append(name)
        else:
            report["updated" if name in stored else "added"].append(name)

    for name in stored.keys() - on_disk.keys():
        collection.delete(where={"source": name})
        report["removed"].append(name)
    return report


def ingest_folder(folder: Path = DATA_DIR) -> dict[str, int]:
    """Re-ingest every file, changed or not."""
    return {p.name: ingest_file(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED_TYPES}


if __name__ == "__main__":
    if "--all" in sys.argv:
        for name, n in ingest_folder().items():
            print(f"{name}: {n} chunks")
    else:
        for status, names in sync_folder().items():
            if names:
                print(f"{status:>9}: {', '.join(names)}")
    print(f"OCR for scanned PDFs: {'on' if ocr_available() else 'off (pip install rapidocr_onnxruntime)'}")
    print(f"Total chunks in store: {get_collection().count()}")
