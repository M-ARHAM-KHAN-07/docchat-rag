"""Chroma keeps text + metadata in a normal SQLite file. This queries it with plain SQL.
(Read-only peek for learning. The app itself always goes through Chroma.)

Run:   python -m scripts.peek_sqlite
"""
import sqlite3

from app.config import CHROMA_DIR

db = sqlite3.connect(CHROMA_DIR / "chroma.sqlite3")

print("Tables:", [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")])

print("\nSQL: one row per (chunk, metadata key):")
sql = """
SELECT e.embedding_id, m.key, substr(coalesce(m.string_value, m.int_value), 1, 50)
FROM embeddings e JOIN embedding_metadata m ON m.id = e.id
WHERE e.embedding_id = 'employee_handbook.md-p1-c1'
"""
for row in db.execute(sql):
    print("  ", row)

print("\nSQL: how many chunks per file?")
for row in db.execute("""SELECT string_value, COUNT(*) FROM embedding_metadata
                         WHERE key = 'source' GROUP BY string_value"""):
    print("  ", row)
