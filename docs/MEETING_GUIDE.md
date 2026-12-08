# Meeting Guide: RAG Document Chatbot

## 1. What is RAG? (1 minute)

**Retrieval-Augmented Generation** means: before the AI answers, we **look up** the relevant passages in our own documents and **hand them to the model** along with the question. The model answers from those passages, not from memory.

> **Analogy:** an open-book exam. The LLM is a smart student. Retrieval is finding the right pages in the book. The student answers from those pages and says which page each fact came from.

**Why not just ask ChatGPT?**
- The LLM has never seen our internal documents.
- LLMs can make things up ("hallucinate"). With RAG every answer is tied to a source we can check.
- To update knowledge, we just add a document. No retraining.

**The two phases:**
1. **Ingest (once per document):** load → split into chunks → turn each chunk into a vector (embedding) → store in a vector database.
2. **Query (every question):** turn the question into a vector → find the nearest chunks → give them to the LLM → answer + sources.

An **embedding** is a list of numbers that captures meaning. Each chunk gets exactly one embedding (here, 384 numbers), and so does each question. Texts with similar meaning get vectors that are close together, so "vacation days" finds "paid time off" even without shared words. Chroma stores one record per chunk: the vector, the text and the source.

**What makes this more than a basic RAG demo:**
1. **Two safeguards against made-up answers:** a distance threshold, then a strict prompt rule.
2. **Conversation memory:** follow-up questions are rewritten into standalone questions before retrieval.
3. **Cost and speed made visible:** every answer shows its time per step and the tokens used.
4. **LLM-as-judge:** a bigger model checks that every claim is supported by the sources.
5. **Evaluation set:** 13 in-scope, 5 out-of-scope and 3 follow-up questions, scored automatically.

## 2. Why each tool was picked

| Tool | Why | Alternatives considered |
|---|---|---|
| **FastAPI** | Fast, modern Python web framework. Generates interactive API docs at `/docs` automatically. | Flask (older, no auto docs) |
| **Chroma** | Local vector DB with nothing to set up. Saves to a folder and stores text + metadata (source, page) with the vectors. | FAISS (vectors only, we'd manage text/metadata ourselves); Pinecone (hosted, paid) |
| **all-MiniLM-L6-v2** embeddings | Free, runs on a laptop CPU, no API key, no data leaves the machine. Good quality for English. | OpenAI embeddings (paid, data sent out); bge/e5 models (bigger, slightly better) |
| **Groq + gpt-oss-20b** | Free tier, very fast responses (good for a live demo), open-weight model from OpenAI that follows instructions well. | OpenAI gpt-4o-mini (cheap, paid); Ollama (fully offline but needs ~5 GB and a decent machine); Gemini free tier |
| **OpenAI-compatible client** | One code path works with Groq, OpenAI or a local Ollama. Switching is a `.env` change. | Provider-specific SDKs |
| **Plain Python (no LangChain)** | ~200 lines total, every step visible and explainable. | LangChain/LlamaIndex: faster to prototype, but hide the steps |
| **Single HTML page** | One process to run, no extra framework. | Streamlit (a second server to run) |
| **gpt-oss-120b as judge** | A stronger model checking a smaller one is standard practice for LLM-as-judge. The judge only runs when needed, so the extra cost and time are paid only when someone verifies. | RAGAS/DeepEval frameworks (more metrics, more setup); the same model judging itself (weaker check) |
| **Query rewriting for memory** | Retrieval needs a complete question. Sending the whole chat to the vector search finds the wrong chunks. | Sending the chat history to the LLM only (the answer improves, but retrieval still searches for "and the Enterprise one?") |

## 3. Demo script (~10 minutes)

**Before the meeting:** run `uvicorn app.main:app` and open http://localhost:8000 and http://localhost:8000/docs in two tabs. Ask one question to warm up the model, then click **New chat**.

1. **Show the status bar** (*"3 documents, N chunks indexed"*). Explain that the sample docs are a fictional company's handbook, product FAQ and security policy (one per file type).
2. **Normal question:** *"How many vacation days do I get?"* → answer "25 days" with a citation. **Open Sources**: point out the file name, the chunk text and the distance score. *"Every answer can be checked."* Then point at the **metrics line**: *"Total time, time per step and tokens. Tokens are what you pay for with a paid LLM."*
2b. **Conversation memory:** ask *"How much does the Team plan cost?"*, then *"and the Enterprise one?"*, then *"how long is version history on it?"*. Point at the purple **"🔎 Searched for:"** line: *"A follow-up on its own would retrieve the wrong chunks, so we first rewrite it into a complete question."*
2c. **LLM-as-judge:** on any answer, click **Verify with judge** → ✅ Supported. *"A second, bigger model checks that every claim in the answer appears in the sources. It's an automatic hallucination check."*
3. **Question with different wording:** *"Can I work from home?"* → finds the "Remote Work" section even though the words differ. *"That's semantic search through embeddings."*
4. **PDF source:** *"What should I do if I lose my laptop?"* → answer comes from `security_policy.pdf`, page 1.
5. **"I don't know":** *"What is the capital of Australia?"* → the bot refuses, although the LLM knows the answer. *"It answers only from our documents, which is what we want for company knowledge."* The metrics show **0 tokens**: the LLM was never called, so the refusal cost nothing.
6. **Live upload:** first ask *"What is the guest Wi-Fi called?"* → "I don't know". Then upload `demo/wifi_policy.txt` and ask again → "NimbusGuest", with the new file as the source. *"New knowledge is available in seconds, with no retraining."*
7. **API:** switch to the `/docs` tab, run `POST /query` there. *"The UI is just one client. Any system can call this API."*
8. **Quality check:** show the output of `python -m tests.test_questions` (it takes about a minute, so run it before the meeting and keep the output open). Last run:

   | Metric | Result |
   |---|---|
   | Retrieval hit rate | 13/13 |
   | Answer accuracy | 13/13 |
   | Faithfulness (judge) | 13/13 |
   | Correct "I don't know" | 5/5 (incl. the trick question about interns in Japan) |
   | Follow-up questions | 3/3 |
   | Judge catches a made-up answer | yes |
   | Avg latency / tokens | ~2–3 s, ~800 tokens per question |

**A real bug the judge found (a good story to tell):** the first judge run scored faithfulness 12/13. For "benefits", the answer said "a learning budget is also provided", which no retrieved chunk supported. The cause was chunking: one chunk ended with the bare heading `## Learning Budget` while its paragraph went into the next chunk, which wasn't retrieved, so the model filled in the rest. The fix was in chunking, not the prompt: cut chunks *before* headings. After that the score was 13/13. *"Evaluation found a bug in a part of the pipeline you wouldn't think to look at."*

**Where the time goes:** searching the database takes 4 ms. Embedding the question on a laptop CPU takes ~330 ms. Most of the rest is LLM calls. *"The vector search is almost free; the LLM calls are where time and cost go."*

**Talking point for the two safeguards:** "Capital of Australia" is stopped by the distance threshold and the LLM is never called. "Interns in Japan" gets past the threshold because it's about vacation, but the LLM refuses because the context doesn't contain that fact.

**If something fails live:** the LLM is the only external dependency. Check `/health`, then retry. The retrieval part (`python -m app.retrieve "..."`) works fully offline.

## 4. Limitations (be upfront about these)

- **Chunking is simple:** fixed character size, cut before headings where possible. Tables, and answers spread across many sections, can be split badly.
- **Memory is short and costs an extra LLM call:** only the last 3 turns are used, and each follow-up adds ~0.7 s for the rewrite. A wrong rewrite leads to a wrong search; the "Searched for" line makes that visible.
- **The judge is also an LLM.** It's a strong signal, not proof. It can be wrong, and it adds ~1 s and tokens, which is why it runs on demand rather than on every answer.
- **Scanned PDFs** (images) have no text layer. Optional local OCR handles them, but quality depends on the scan, and tables or handwriting may be read badly.
- **The distance threshold (0.9) is a rough filter, not a precise one.** Vague questions score low similarity even when the answer exists: "what is the policy on leaves?" scored 0.80 and was wrongly rejected when the threshold was 0.8. Some off-topic questions score about the same (e.g. "stock price" 0.84). The two groups overlap, so the threshold only blocks clearly unrelated questions and the LLM rule makes the precise decision. `python -m scripts.distance_report` shows the numbers used to tune it.
- **Questions about the bot itself** ("what do you know?") can't be answered from document chunks. The "I don't know" reply lists the loaded documents instead.
- **Small LLM:** a 20B model can occasionally mis-cite or still guess. Bigger models (e.g. gpt-oss-120b, also on Groq) are more reliable.
- **Hosted models get retired:** Groq removes older models over time, so the model name in `.env` may need updating.
- **English-focused embedding model.** For other languages, switch to a multilingual model.
- **No auth, no access control:** everyone sees all documents. Not production-ready as-is.
- **Free tier rate limits** on Groq.
- **Data privacy:** retrieved chunks are sent to Groq. For sensitive data, use Ollama so everything stays local.

## 5. Likely questions and answers

**Q: How is this different from fine-tuning?**
Fine-tuning changes the model's weights. It's expensive, slow to update and can't cite sources. RAG leaves the model unchanged and supplies knowledge at question time. It updates instantly and every answer is traceable. RAG fits "answer from our documents"; fine-tuning fits teaching a style or format.

**Q: How does it know when to say "I don't know"?**
Two safeguards. (1) If no chunk is similar enough to the question (distance above 0.9), we skip the LLM and reply "I don't know". (2) The prompt tells the LLM to answer only from the given context and otherwise reply "I don't know".

**Q: Does our data leave the company?**
Embeddings and storage are 100% local. Only the question and the top few chunks are sent to the LLM (Groq). With Ollama, nothing leaves the machine. It's a config change.

**Q: How much does it cost?**
This demo costs nothing: local embeddings, local DB, Groq free tier. In production with a paid LLM like gpt-4o-mini, a question costs roughly a fraction of a cent (about 1–2k tokens per question).

**Q: Does it scale to thousands of documents?**
Chroma handles hundreds of thousands of chunks on one machine. Beyond that, or for multiple users, move to a server vector DB (pgvector, Qdrant, Weaviate). The code structure stays the same.

**Q: How do you measure quality?**
`tests/test_questions.py` checks five things: retrieval hit rate (was the right document found?), answer accuracy (does the answer contain the known fact?), faithfulness (does the LLM judge say every claim is supported?), "I don't know" correctness on out-of-scope questions, and follow-up questions. It also reports average latency and tokens. In production you'd add a larger labelled set and user feedback (thumbs up/down).

**Q: What is LLM-as-judge, and can you trust it?**
A second LLM grades the first one's answer against the sources. We use a bigger model (120B) to check a smaller one (20B). We tested that it catches mistakes: in the evaluation it correctly rejects a made-up "40 vacation days" answer. It's not perfect, because it's also an LLM, but it scales where human review doesn't. It also found a real chunking bug in this project.

**Q: How does conversation memory work?**
The UI sends the last 3 question/answer pairs with each new question. If there is history, an LLM call rewrites the new question so it stands alone ("and the Enterprise one?" → "How much does the Enterprise plan cost?"), and that rewritten question is used for retrieval. Retrieval only sees one question, so it has to be complete.

**Q: How much does each answer cost?**
The metrics line shows tokens. The average is ~800 tokens per question. At gpt-4o-mini prices that's around a tenth of a cent. "I don't know" answers stopped by the threshold cost 0 tokens.

**Q: What would you improve next?**
Hybrid search (keywords + vectors), a reranker model, streaming answers, user authentication with per-document access rights, and collecting user feedback to grow the evaluation set.

**Q: What happens when a document is updated?**
Each chunk stores a fingerprint (SHA-256 hash) of its file's content. On startup, or when you click **Rescan**, the app compares every file in `data/` with the stored fingerprints. New files are indexed, edited files have their old chunks deleted and are re-indexed, deleted files have their chunks removed, and unchanged files are skipped, so nothing is re-embedded needlessly. This is called **incremental indexing**. Without it, a RAG system keeps answering from outdated versions ("stale index"), which is one of the most common problems in real deployments.

**Q: What about scanned documents?**
A scanned PDF is just pictures: there's no text to extract, so it would produce 0 chunks. The app detects pages with no text layer and runs local OCR (RapidOCR) on the images. If OCR isn't installed, the upload shows a clear warning instead of failing silently.

**Q: Why chunk at all? Why not give the whole document to the LLM?**
Cost, speed and focus. Sending 3 relevant paragraphs is cheaper and faster than sending 300 pages, and models answer more accurately when the context is focused. It also tells us exactly which passage supports the answer.

**Q: What's the overlap for?**
If a sentence falls on a chunk boundary, the overlap makes sure it appears complete in at least one chunk.
