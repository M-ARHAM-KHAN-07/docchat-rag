"""Retrieval: find the chunks most similar to the question.

Run directly to test:   python -m app.retrieve "How many vacation days do I get?"
"""
import sys

from app.config import MAX_DISTANCE, TOP_K
from app.store import get_collection


def retrieve(question: str, top_k: int = TOP_K, max_distance: float = MAX_DISTANCE) -> list[dict]:
    """Return up to top_k chunks, closest first. Chunks farther than max_distance are dropped
    (distance 0 = same meaning, 1 = unrelated)."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    # Chroma embeds the question with the same model used for the chunks, then
    # does a nearest-neighbour search.
    res = collection.query(query_texts=[question], n_results=min(top_k, collection.count()))

    chunks = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if dist <= max_distance:
            chunks.append({
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "distance": round(dist, 3),
            })
    return chunks


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How many vacation days do I get?"
    print(f"Question: {q}\n")
    results = retrieve(q, max_distance=2.0)  # show everything so we can see the distances
    for r in results:
        flag = "KEEP" if r["distance"] <= MAX_DISTANCE else "DROP"
        print(f"[{flag}] distance={r['distance']}  {r['source']} p{r['page']}")
        print("   " + r["text"][:150].replace("\n", " ") + "...\n")
