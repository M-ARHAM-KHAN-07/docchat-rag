"""LLM-as-judge: a second (bigger) model checks whether an answer is supported by its sources.

This catches "hallucinations": claims in the answer that the sources don't back up.
Run directly to see it catch a wrong answer:   python -m app.judge
"""
import json

from app.config import JUDGE_MODEL
from app.llm import chat

JUDGE_PROMPT = """You are a strict fact-checker for a question-answering system.
You get SOURCES and an ANSWER. Check whether every factual claim in the ANSWER is supported by the SOURCES.
Ignore citation markers like [1]. Do not use outside knowledge.
Respond with JSON only, in this format:
{"verdict": "supported" | "partially_supported" | "unsupported", "reason": "<one short sentence>"}"""


def judge(question: str, answer: str, sources: list[dict]) -> dict:
    if not sources:
        return {"verdict": "not_applicable", "reason": "No sources to check against (the bot said it doesn't know)."}

    context = "\n\n".join(f"[{i}] {s['text']}" for i, s in enumerate(sources, start=1))
    result = chat(
        [{"role": "system", "content": JUDGE_PROMPT},
         {"role": "user", "content": f"SOURCES:\n{context}\n\nQUESTION: {question}\n\nANSWER: {answer}"}],
        model=JUDGE_MODEL,
        response_format={"type": "json_object"},  # ask the API for valid JSON
    )
    try:
        verdict = json.loads(result["text"])
    except json.JSONDecodeError:
        verdict = {"verdict": "unknown", "reason": result["text"][:200]}
    verdict["judge_model"] = JUDGE_MODEL
    verdict["ms"] = result["ms"]
    return verdict


if __name__ == "__main__":
    source = [{"text": "Full-time employees receive 25 days of paid vacation per year, plus public holidays."}]
    q = "How many vacation days do I get?"
    print("Correct answer ->", judge(q, "You get 25 days of paid vacation per year. [1]", source))
    print("Wrong answer   ->", judge(q, "You get 40 days of paid vacation and a free gym membership. [1]", source))
