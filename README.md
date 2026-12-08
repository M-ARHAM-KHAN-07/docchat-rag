# DocChat: RAG over your documents

![Python](https://img.shields.io/badge/Python-3.10%2B-14213D?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-4A6FA5?logo=fastapi&logoColor=white)
![Chroma](https://img.shields.io/badge/Chroma-vector%20store-4A6FA5)
![LLM](https://img.shields.io/badge/LLM-gpt--oss%20via%20Groq-FC7A1E)
![License](https://img.shields.io/badge/license-MIT-14213D)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **only from your own documents** (PDF, TXT, Markdown), cites the exact passages it used, and says **"I don't know"** instead of making things up.

![DocChat answering a question with a citation, timing and token metrics](docs/screenshot-answer.png)

## Features

- **Grounded answers with citations:** every answer links to the chunks it came from (file, page, similarity).
- **Two hallucination guards:** a similarity threshold that skips the LLM entirely for off-topic questions, then a strict "answer only from context" prompt.
- **Conversation memory:** follow-ups like *"and the Enterprise one?"* are rewritten into standalone questions before retrieval.
- **LLM-as-judge:** a larger model checks that every claim in an answer is supported by its sources.
- **Cost and latency visibility:** time per pipeline step and tokens used, shown on every answer.
- **Evaluation suite:** scores retrieval, accuracy, faithfulness, refusals and follow-ups.
- **Live ingestion:** drag a file into the UI and it's searchable seconds later.
- **Incremental indexing:** on start (or **Rescan**), only new or edited files are re-embedded, and chunks of deleted files are removed. Files are compared by content fingerprint (SHA-256).
- **OCR for scanned PDFs (optional):** pages that are images are read with RapidOCR, locally.
- **Provider-agnostic:** works with Groq, OpenAI or a fully local Ollama by editing `.env`.

## How it works

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Chunk<br/>~800 chars] --> C[Embed<br/>MiniLM, local] --> D[(Chroma)]
    Q[Question] --> RW[Rewrite follow-up] --> R[Retrieve top-4]
    D --> R --> G{Similar<br/>enough?}
    G -- no --> IDK["I don't know"<br/>no LLM call]
    G -- yes --> LLM[LLM answers<br/>from context only] --> ANS[Answer + citations<br/>+ metrics]
    ANS -. on demand .-> J[Judge model<br/>fact-checks]
```

Full diagram and step-by-step explanation: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Evaluation results

`python -m tests.test_questions` on the bundled sample documents:

| Metric | Result |
|---|---|
| Retrieval hit rate | 13 / 13 |
| Answer accuracy | 13 / 13 |
| Faithfulness (LLM judge) | 13 / 13 |
| Correct "I don't know" on out-of-scope questions | 5 / 5 |
| Follow-up questions (memory) | 3 / 3 |
| Judge catches a fabricated answer | yes |
| Average latency / tokens per question | ~2–3 s / ~800 |

> **A bug found by evaluation:** the first judge run scored faithfulness 12/13. A chunk ended with a bare `## Learning Budget` heading, so the model inferred content it never saw. Changing the chunker to cut *before* headings fixed it.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI | Typed endpoints and auto-generated docs at `/docs` |
| Vector store | Chroma | Local, zero setup, stores text and metadata with vectors |
| Embeddings | all-MiniLM-L6-v2 | Free, runs on CPU, no data leaves the machine |
| LLM | `gpt-oss-20b` on Groq | Free tier, fast, open-weight |
| Judge | `gpt-oss-120b` on Groq | A stronger model to grade a smaller one |
| UI | Single HTML page | No build step, served by FastAPI |
| Orchestration | Plain Python | ~400 lines, every step readable (no LangChain) |

## Quick start

Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/M-ARHAM-KHAN-07/docchat-rag.git
cd docchat-rag
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
# then put your key in .env as LLM_API_KEY
uvicorn app.main:app
```

Open **http://localhost:8000** for the chat or **http://localhost:8000/docs** for the interactive API.

On every start, `data/` is synced with the index automatically. The embedding model (~80 MB) downloads once.

**Scanned PDFs:** to index PDFs that are only images, also run `pip install rapidocr_onnxruntime==1.4.4`. Without it, such files are reported as "no text found" instead of being indexed silently with 0 chunks.

### Keeping the index up to date

| You… | What happens |
|---|---|
| Upload a file in the UI | Indexed immediately. Uploading a file with the same name replaces the old version. |
| Add, edit or delete a file in `data/` directly | Picked up on the next server start, by clicking **Rescan** in the UI, or with `python -m app.ingest` |
| Change `CHUNK_SIZE` / `CHUNK_OVERLAP` | Run `python -m app.ingest --all` to rebuild everything |

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Status, chunk count, loaded documents, model |
| `POST` | `/ingest` | Upload PDF/TXT/MD files (multipart `files`) |
| `POST` | `/sync` | Re-scan `data/`: index new/edited files, remove deleted ones |
| `POST` | `/query` | `{"question": "...", "history": [...]}` → answer, cited sources, metrics |
| `POST` | `/verify` | `{"question", "answer", "sources"}` → judge verdict and reason |

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "How many vacation days do I get?"}'
```

## Project structure

```
app/
├── config.py      settings from .env
├── store.py       Chroma collection + embedding model
├── ingest.py      load → chunk → embed → store
├── retrieve.py    similarity search + distance threshold
├── generate.py    follow-up rewrite, prompt, answer, metrics
├── judge.py       LLM-as-judge faithfulness check
├── llm.py         single LLM client (timing + token counts)
└── main.py        FastAPI endpoints, serves the UI
static/index.html  chat UI
data/              sample documents (fictional company)
demo/              a file to upload live during a demo
tests/             evaluation suite
scripts/           sample PDF generator, threshold tuning, embedding explainers
docs/              architecture, meeting guide, screenshots
```

## Developer commands

```bash
python -m app.ingest                         # sync data/ with the index (only changed files)
python -m app.ingest --all                   # rebuild the whole index
python -m app.retrieve "vacation days"       # inspect retrieved chunks and distances
python -m app.generate "learning budget?"    # run the full pipeline in the terminal
python -m app.judge                          # judge accepts a true answer, rejects a fake one
python -m scripts.distance_report            # data for tuning MAX_DISTANCE
python -m scripts.explain_embeddings         # tokens → 384-number vectors, stored records, filters
python -m tests.test_questions               # evaluation suite (~1 min)
```

To start from scratch, stop the server and delete `chroma_db/`.

## Configuration

All settings live in `.env` (see [.env.example](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | none | Key for the LLM provider |
| `LLM_BASE_URL` | Groq | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Answer model ([Groq models](https://console.groq.com/docs/models)) |
| `JUDGE_MODEL` | `openai/gpt-oss-120b` | Fact-checking model |
| `TOP_K` | `4` | Chunks retrieved per question |
| `MAX_DISTANCE` | `0.9` | Cosine-distance cutoff (0 = same meaning, 1 = unrelated) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Characters per chunk / shared between neighbours |

**Switching providers:**
- OpenAI: `LLM_BASE_URL=https://api.openai.com/v1`, `LLM_MODEL=gpt-4o-mini`, `JUDGE_MODEL=gpt-4o`
- Ollama (fully local): `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.1`, `LLM_API_KEY=ollama`

## Limitations

- Fixed-size chunking: tables and answers spread across sections can be split badly.
- The distance threshold is a coarse filter, so vague questions and off-topic questions can score alike. The prompt rule makes the final call.
- OCR is optional and quality depends on the scan. The embedding model is English-focused.
- No authentication or per-document access control.
- Retrieved chunks are sent to the LLM provider. Use Ollama for fully local processing.

## Roadmap

- [ ] Hybrid search (BM25 + vectors) and a reranker
- [ ] Agentic RAG: let the model decide when and what to search
- [ ] Expose search as an MCP server for other AI tools
- [ ] Streaming responses
- [ ] Auth and per-document permissions

## License

[MIT](LICENSE)
