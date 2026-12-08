"""The vector store: a Chroma collection saved to disk.

Chroma's default embedding function is all-MiniLM-L6-v2 (runs locally via ONNX,
free, no API key). It turns text into a 384-number vector. Chroma calls it
automatically whenever we add documents or query.
"""
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from app.config import CHROMA_DIR

COLLECTION_NAME = "documents"

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_embedder = DefaultEmbeddingFunction()  # load the model once, reuse it for every call


def get_collection():
    return _client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_embedder,
        metadata={"hnsw:space": "cosine"},  # distance = 1 - cosine similarity
    )
