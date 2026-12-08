"""Evaluation: a small set of questions with known answers.

Checks:
  - Retrieval:    did the expected document appear in the sources?
  - Answer:       does the answer contain the expected fact?
  - Faithfulness: does the LLM judge say every claim is supported by the sources?
  - IDK:          for out-of-scope questions, did the bot say "I don't know"?
  - Memory:       are follow-up questions ("and the Enterprise one?") answered correctly?
  - Cost/speed:   average latency and tokens per question

Run:   python -m tests.test_questions
"""
import time

from app.generate import answer
from app.judge import judge

# (question, expected source file, words that must ALL appear in the answer)
IN_SCOPE = [
    ("How many vacation days do full-time employees get?", "employee_handbook.md", ["25"]),
    ("How many days per week can I work remotely?", "employee_handbook.md", ["3"]),
    ("What is the annual learning budget?", "employee_handbook.md", ["1,200"]),
    ("How long is parental leave for primary caregivers?", "employee_handbook.md", ["16"]),
    ("How much does the Team plan cost?", "product_faq.txt", ["8"]),
    ("What is the maximum file size on the Free plan?", "product_faq.txt", ["2 GB"]),
    ("How long do deleted files stay in the Trash?", "product_faq.txt", ["30"]),
    ("Where is customer data stored?", "product_faq.txt", ["Frankfurt", "Dublin"]),
    ("What is the minimum password length?", "security_policy.pdf", ["14"]),
    ("Within how long must a lost laptop be reported?", "security_policy.pdf", ["1 hour"]),
    # vague, short phrasings (these score lower similarity, so they test the threshold)
    ("what is the policy on leaves?", "employee_handbook.md", ["25"]),
    ("pricing", "product_faq.txt", ["8"]),
    ("benefits", "employee_handbook.md", []),
]

# Questions the documents do NOT answer -> expected "I don't know"
OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Who won the 2022 football World Cup?",
    "What is the company's stock price?",
    "How do I bake sourdough bread?",
    # tricky: the topic (vacation) is in the docs but this fact is not
    "How many vacation days do part-time interns get in Japan?",
]

# Conversation memory: (previous turns, follow-up question, words expected in the answer)
FOLLOW_UPS = [
    ([("How much does the Team plan cost?", "The Team plan costs 8 EUR per user per month.")],
     "and the Enterprise one?", ["20"]),
    ([("How much does the Team plan cost?", "The Team plan costs 8 EUR per user per month."),
      ("and the Enterprise one?", "The Enterprise plan costs 20 EUR per user per month.")],
     "how long is version history on it?", ["365"]),
    ([("How long is parental leave for primary caregivers?", "16 weeks of fully paid leave.")],
     "and for secondary caregivers?", ["6"]),
]


def normalize(text: str) -> str:
    """LLMs sometimes emit non-breaking spaces/hyphens; turn them into plain ones."""
    for odd, plain in ((" ", " "), (" ", " "), ("‑", "-")):
        text = text.replace(odd, plain)
    return text.lower()


def is_idk(text: str) -> bool:
    return "i don't know" in text.lower()


def contains_all(text: str, words: list[str]) -> bool:
    return all(normalize(w) in normalize(text) for w in words)


def main():
    all_metrics = []
    retrieval_ok = answer_ok = faithful_ok = idk_ok = memory_ok = 0

    print("=== In-scope questions ===")
    for q, expected_src, must_contain in IN_SCOPE:
        r = answer(q)
        all_metrics.append(r["metrics"])
        hit = expected_src in {s["source"] for s in r["sources"]}
        correct = contains_all(r["answer"], must_contain)
        verdict = judge(q, r["answer"], r["sources"])["verdict"]
        retrieval_ok += hit
        answer_ok += correct
        faithful_ok += verdict == "supported"
        ok = hit and correct and verdict == "supported"
        print(f"[{'PASS' if ok else 'FAIL'}] {q}")
        print(f"       retrieval={'ok' if hit else 'MISS'}  answer={'ok' if correct else 'WRONG'}  judge={verdict}")
        print(f"       -> {r['answer'][:160]}")

    print("\n=== Out-of-scope questions (expect \"I don't know\") ===")
    for q in OUT_OF_SCOPE:
        r = answer(q)
        all_metrics.append(r["metrics"])
        ok = is_idk(r["answer"])
        idk_ok += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {q}\n       -> {r['answer'][:110]}")

    print("\n=== Follow-up questions (conversation memory) ===")
    for turns, q, must_contain in FOLLOW_UPS:
        history = [{"question": tq, "answer": ta} for tq, ta in turns]
        r = answer(q, history)
        all_metrics.append(r["metrics"])
        ok = contains_all(r["answer"], must_contain)
        memory_ok += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {q}")
        print(f"       searched for: {r['question_used']}\n       -> {r['answer'][:160]}")

    print("\n=== Judge self-test (it must catch a made-up answer) ===")
    src = [{"text": "Full-time employees receive 25 days of paid vacation per year, plus public holidays."}]
    caught = judge("Vacation days?", "You get 40 vacation days and a free gym membership.", src)["verdict"] != "supported"
    print(f"[{'PASS' if caught else 'FAIL'}] fabricated answer flagged as not supported")

    n, m, f = len(IN_SCOPE), len(OUT_OF_SCOPE), len(FOLLOW_UPS)
    avg = lambda key: round(sum(x.get(key, 0) for x in all_metrics) / len(all_metrics))
    print("\n=== Summary ===")
    print(f"Retrieval hit rate     : {retrieval_ok}/{n}")
    print(f"Answer accuracy        : {answer_ok}/{n}")
    print(f"Faithfulness (judge)   : {faithful_ok}/{n}")
    print(f"Correct 'I don't know' : {idk_ok}/{m}")
    print(f"Follow-up questions    : {memory_ok}/{f}")
    print(f"Judge catches fakes    : {'yes' if caught else 'NO'}")
    print(f"Avg latency            : {avg('total_ms')} ms per question")
    print(f"Avg tokens             : {avg('prompt_tokens') + avg('completion_tokens')} per question")


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    print(f"(evaluation took {time.perf_counter() - start:.0f} s)")
