"""FastAPI app: API endpoints + serves the chat UI.

Run:   uvicorn app.main:app --reload
Then open http://localhost:8000 (UI) or http://localhost:8000/docs (API docs)
"""
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import (DATA_DIR, DEMO_MODE, LLM_MODEL, MAX_QUESTION_CHARS, RATE_LIMIT,
                        ROOT, SUPPORTED_TYPES)
from app.generate import answer
from app.ingest import ingest_file, ocr_available, sync_folder
from app.judge import judge
from app.store import get_collection

NO_TEXT_HINT = ("no text found. It is probably a scanned PDF (images only)."
                " Install OCR with: pip install rapidocr_onnxruntime, then upload it again.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # On every start: index new/changed files in data/, drop chunks of deleted files.
    report = sync_folder()
    print("Index sync:", {k: v for k, v in report.items() if v})
    yield


app = FastAPI(title="RAG Document Chatbot", lifespan=lifespan)

_calls: dict[str, deque] = defaultdict(deque)  # visitor IP -> times of recent LLM calls


def guard(request: Request) -> None:
    """Demo mode only: allow RATE_LIMIT LLM calls per visitor per hour."""
    if not DEMO_MODE:
        return
    # Behind a proxy (Spaces), the real visitor IP is the first X-Forwarded-For entry.
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
    ip = ip.split(",")[0].strip()
    now, recent = time.time(), _calls[ip]
    while recent and now - recent[0] > 3600:
        recent.popleft()
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(429, f"Demo limit reached ({RATE_LIMIT} questions per hour). "
                                 "Run it locally for unlimited use.")
    recent.append(now)


def no_demo() -> None:
    if DEMO_MODE:
        raise HTTPException(403, "Uploads are disabled in the public demo. Run it locally to use your own files.")


class Turn(BaseModel):
    question: str
    answer: str


class QueryRequest(BaseModel):
    question: str
    history: list[Turn] = []  # previous turns, so follow-up questions work


class VerifyRequest(BaseModel):
    question: str
    answer: str
    sources: list[dict]


@app.get("/health")
def health():
    collection = get_collection()
    counts: dict[str, int] = {}
    for m in collection.get(include=["metadatas"])["metadatas"]:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return {
        "status": "ok",
        "chunks_in_store": collection.count(),
        "llm_model": LLM_MODEL,
        "documents": [{"name": n, "chunks": c} for n, c in sorted(counts.items())],
        "ocr": ocr_available(),
        "demo": DEMO_MODE,
    }


@app.post("/ingest")
async def ingest(files: list[UploadFile]):
    """Upload one or more PDF/TXT/MD files. They are saved to data/ and ingested."""
    no_demo()
    results, warnings = {}, []
    for f in files:
        name = Path(f.filename).name  # strip any folder path from the uploaded name
        if Path(name).suffix.lower() not in SUPPORTED_TYPES:
            raise HTTPException(400, f"{name}: only PDF, TXT and MD files are supported")
        path = DATA_DIR / name
        path.write_bytes(await f.read())  # same name = the file is replaced and re-indexed
        results[name] = ingest_file(path)
        if results[name] == 0:
            warnings.append(f"{name}: {NO_TEXT_HINT}")
    return {"ingested": results, "warnings": warnings, "chunks_in_store": get_collection().count()}


@app.post("/sync")
def sync():
    """Re-scan data/: index new or edited files, remove chunks of deleted files."""
    no_demo()
    report = sync_folder()
    return {**report, "warnings": [f"{n}: {NO_TEXT_HINT}" for n in report["no_text"]],
            "chunks_in_store": get_collection().count()}


@app.post("/query")
def query(req: QueryRequest, request: Request):
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    if len(req.question) > MAX_QUESTION_CHARS:
        raise HTTPException(400, f"Question is too long (max {MAX_QUESTION_CHARS} characters)")
    guard(request)
    return answer(req.question, [t.model_dump() for t in req.history[-3:]])


@app.post("/verify")
def verify(req: VerifyRequest, request: Request):
    """LLM-as-judge: is every claim in the answer supported by the sources?"""
    guard(request)
    return judge(req.question, req.answer, req.sources)


@app.get("/")
def ui():
    return FileResponse(ROOT / "static" / "index.html")
