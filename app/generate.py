"""Generation: (rewrite follow-ups) -> retrieve -> build prompt -> ask the LLM.

Run directly to test the whole pipeline:   python -m app.generate "What is the learning budget?"
"""
import sys
import time

from app.config import LLM_MODEL
from app.llm import chat
from app.retrieve import retrieve
from app.store import get_collection

IDK = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions using ONLY the context provided.
Rules:
- Use only facts from the context. Do not use outside knowledge.
- Always cite the sources you used with their numbers in plain square brackets, like [1] or [2].
- If the context does not contain the answer, reply exactly: "{IDK}"
- Be concise. Write plain text, no markdown formatting."""

REWRITE_PROMPT = """Rewrite the user's latest question so it can be understood without the conversation.
Replace references like "it", "that", "and for X?" with the specific thing they refer to,
usually the subject of the most recent turn. Keep the user's meaning; do not add new topics.
If the question is already standalone, return it unchanged.
Return only the rewritten question, nothing else.

Example:
User: How much does the Team plan cost?
Assistant: 8 EUR per user per month.
User: And the Enterprise one?
Assistant: 20 EUR per user per month.
Latest question: what's the version history on it?
Rewritten: How long is version history on the Enterprise plan?"""


# ---------- Conversation memory: turn a follow-up into a standalone question ----------
def rewrite_question(question: str, history: list[dict]) -> tuple[str, dict | None]:
    """Uses the last few turns so that e.g. 'and the Enterprise one?' becomes
    'How much does the Enterprise plan cost?'. Retrieval needs the full question."""
    if not history:
        return question, None
    convo = "\n".join(f"User: {h['question']}\nAssistant: {h['answer'][:500]}" for h in history[-3:])
    result = chat(
        [{"role": "system", "content": REWRITE_PROMPT},
         {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest question: {question}"}],
        model=LLM_MODEL,
    )
    return (result["text"] or question), result


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def idk_answer() -> str:
    """'I don't know' + which documents we do have, so the user knows what to ask about."""
    metadatas = get_collection().get(include=["metadatas"])["metadatas"]
    docs = sorted({m["source"] for m in metadatas})
    hint = f" I can answer questions about: {', '.join(docs)}." if docs else " No documents are loaded yet."
    return IDK + hint


def answer(question: str, history: list[dict] | None = None) -> dict:
    """The full RAG pipeline. Returns the answer, its sources, and metrics (time + tokens)."""
    t_start = time.perf_counter()
    metrics = {"rewrite_ms": 0, "retrieval_ms": 0, "llm_ms": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def add_llm_usage(result, key):
        metrics[key] += result["ms"]
        metrics["prompt_tokens"] += result["prompt_tokens"]
        metrics["completion_tokens"] += result["completion_tokens"]

    def finish(text, sources):
        metrics["total_ms"] = round((time.perf_counter() - t_start) * 1000)
        return {"answer": text, "sources": sources, "question_used": standalone, "metrics": metrics}

    # Step 0: conversation memory (only if there is history)
    standalone, rw = rewrite_question(question, history or [])
    if rw:
        add_llm_usage(rw, "rewrite_ms")

    # Step 1: retrieve
    t = time.perf_counter()
    chunks = retrieve(standalone)
    metrics["retrieval_ms"] = round((time.perf_counter() - t) * 1000)

    # Guard 1: nothing relevant retrieved -> don't even call the LLM.
    if not chunks:
        return finish(idk_answer(), [])

    # Step 2: generate. Guard 2: the system prompt tells the LLM to say IDK if the context isn't enough.
    gen = chat(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": build_prompt(standalone, chunks)}],
        model=LLM_MODEL,
    )
    add_llm_usage(gen, "llm_ms")
    text = gen["text"]

    if "i don't know" in text.lower():
        return finish(idk_answer(), [])

    # Show only the chunks the answer actually cites ([1], [2]...). If it cites none, show all.
    # "ref" keeps the original number so the UI label matches the [n] in the answer.
    numbered = [{**c, "ref": i} for i, c in enumerate(chunks, start=1)]
    cited = [c for c in numbered if f"[{c['ref']}]" in text]
    return finish(text, cited or numbered)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the learning budget?"
    result = answer(q)
    print(f"Q: {q}\nA: {result['answer']}\n")
    for s in result["sources"]:
        print(f"  [{s['ref']}] {s['source']} p{s['page']} (distance {s['distance']})")
    print(f"\nMetrics: {result['metrics']}")
