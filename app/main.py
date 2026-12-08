"""FastAPI app: API endpoints + serves the chat UI.

Run:   uvicorn app.main:app --reload
Then open http://localhost:8000 (UI) or http://localhost:8000/docs (API docs)
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import DATA_DIR, LLM_MODEL, ROOT, SUPPORTED_TYPES
from app.generate import answer
from app.ingest import ingest_file, ingest_folder
from app.judge import judge
from app.store import get_collection


@asynccontextmanager
async def lifespan(app: FastAPI):
    # First run: if the vector store is empty, ingest the sample documents in data/.
    if get_collection().count() == 0:
        ingest_folder()
    yield


app = FastAPI(title="RAG Document Chatbot", lifespan=lifespan)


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
    }


@app.post("/ingest")
async def ingest(files: list[UploadFile]):
    """Upload one or more PDF/TXT/MD files. They are saved to data/ and ingested."""
    results = {}
    for f in files:
        name = Path(f.filename).name  # strip any folder path from the uploaded name
        if Path(name).suffix.lower() not in SUPPORTED_TYPES:
            raise HTTPException(400, f"{name}: only PDF, TXT and MD files are supported")
        path = DATA_DIR / name
        path.write_bytes(await f.read())
        results[name] = ingest_file(path)
    return {"ingested": results, "chunks_in_store": get_collection().count()}


@app.post("/query")
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question is empty")
    return answer(req.question, [t.model_dump() for t in req.history])


@app.post("/verify")
def verify(req: VerifyRequest):
    """LLM-as-judge: is every claim in the answer supported by the sources?"""
    return judge(req.question, req.answer, req.sources)


@app.get("/")
def ui():
    return FileResponse(ROOT / "static" / "index.html")
