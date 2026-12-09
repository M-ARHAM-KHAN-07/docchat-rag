"""All settings in one place, read from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Folders
DATA_DIR = ROOT / "data"          # where documents live
CHROMA_DIR = ROOT / "chroma_db"   # where the vector database is saved

# LLM (any OpenAI-compatible API: Groq, OpenAI, Ollama...)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
# The "judge" that checks answers is a bigger model than the one that writes them.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")

# Retrieval / chunking
TOP_K = int(os.getenv("TOP_K", 4))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", 0.9))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}

# Public demo (e.g. Hugging Face Spaces): no uploads/rescans, and a per-visitor limit
# on LLM calls so strangers can't use up the API key's quota.
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes")
RATE_LIMIT = int(os.getenv("RATE_LIMIT", 20))  # LLM calls per visitor per hour (demo mode only)
MAX_QUESTION_CHARS = 500
