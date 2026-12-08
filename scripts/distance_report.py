"""Helps choose MAX_DISTANCE: prints the closest-chunk distance for questions the
documents DO cover and questions they DON'T. A good threshold sits between the two groups.

Run:   python -m scripts.distance_report
"""
from app.retrieve import retrieve
from tests.test_questions import IN_SCOPE, OUT_OF_SCOPE

# Short / vague phrasings real users type
VAGUE = [
    "what is the policy on leaves?",
    "leave policy",
    "pricing",
    "security rules",
    "work from home",
    "benefits",
]


def best(q):
    r = retrieve(q, max_distance=2.0)
    return (r[0]["distance"], r[0]["source"]) if r else (None, None)


for title, qs in [("COVERED (specific)", [q for q, _, _ in IN_SCOPE]),
                  ("COVERED (vague)", VAGUE),
                  ("NOT COVERED", OUT_OF_SCOPE)]:
    print(f"\n{title}")
    for q in qs:
        d, src = best(q)
        print(f"  {d:.3f}  {q}   ({src})")
