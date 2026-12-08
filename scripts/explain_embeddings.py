"""Shows what happens inside: tokens -> 384 numbers, what Chroma stores, and filtering.

Run:   python -m scripts.explain_embeddings
"""
import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.store import _embedder, get_collection

question = "How many vacation days do I get?"
collection = get_collection()
chunk = collection.get(ids=["employee_handbook.md-p1-c1"])["documents"][0]

# 1. Tokenization: text -> word pieces
tok = ONNXMiniLM_L6_V2().tokenizer  # the same MiniLM model Chroma's default uses
q_tokens = tok.encode(question).tokens
c_tokens = tok.encode(chunk).tokens
print("1) TOKENS")
print(f"   question -> {len([t for t in q_tokens if t != '[PAD]'])} tokens: {[t for t in q_tokens if t != '[PAD]']}")
print(f"   chunk    -> {len([t for t in c_tokens if t != '[PAD]'])} tokens (first 15): {c_tokens[:15]}")

# 2. Both become exactly 384 numbers
q_vec, c_vec = np.array(_embedder([question])[0]), np.array(_embedder([chunk])[0])
print("\n2) EMBEDDINGS")
print(f"   question vector: {len(q_vec)} numbers, first 6: {np.round(q_vec[:6], 3)}")
print(f"   chunk vector   : {len(c_vec)} numbers, first 6: {np.round(c_vec[:6], 3)}")

# 3. Similarity = angle between vectors
for label, text in [("chunk about vacation", chunk), ("'capital of Australia'", "What is the capital of Australia?")]:
    v = np.array(_embedder([text])[0])
    cos = float(q_vec @ v / (np.linalg.norm(q_vec) * np.linalg.norm(v)))
    print(f"   question vs {label:24s}: similarity {cos:.3f} -> distance {1 - cos:.3f}")

# 4. What one stored record looks like
rec = collection.get(ids=["employee_handbook.md-p1-c1"], include=["documents", "metadatas", "embeddings"])
print("\n3) ONE STORED RECORD")
print(f"   id        : {rec['ids'][0]}")
print(f"   embedding : [{', '.join(f'{x:.3f}' for x in rec['embeddings'][0][:4])}, ... ] ({len(rec['embeddings'][0])} numbers)")
print(f"   document  : {rec['documents'][0][:70]!r}...")
print(f"   metadata  : {rec['metadatas'][0]}")

# 5. SQL-like filtering on metadata (WHERE) combined with vector search
print("\n4) FILTERS (like SQL WHERE)")
only_pdf = collection.get(where={"source": "security_policy.pdf"})
print(f"   get WHERE source = 'security_policy.pdf'   -> {len(only_pdf['ids'])} chunks")
has_word = collection.get(where_document={"$contains": "EUR"})
print(f"   get WHERE text CONTAINS 'EUR'              -> {has_word['ids']}")
res = collection.query(query_texts=["password rules"], n_results=2, where={"source": "employee_handbook.md"})
print(f"   vector search 'password rules' ONLY in handbook -> {res['ids'][0]}  distances {np.round(res['distances'][0], 3)}")
