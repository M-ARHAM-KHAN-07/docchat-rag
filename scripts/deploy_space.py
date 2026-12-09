"""Publish the public demo to a Hugging Face Space (Docker SDK).

One-time setup:
    pip install huggingface_hub
    hf auth login                      # paste a token with "write" access
Then:
    python -m scripts.deploy_space <your-hf-username>/docchat

Only the files listed in FILES are uploaded, so .env, chroma_db/ and any personal
documents in data/ never leave your machine. Add LLM_API_KEY as a Space secret.
"""
import sys

from huggingface_hub import HfApi

from app.config import ROOT

FILES = [
    "Dockerfile", "requirements.txt", "LICENSE",
    "app/__init__.py", "app/config.py", "app/store.py", "app/ingest.py", "app/retrieve.py",
    "app/llm.py", "app/generate.py", "app/judge.py", "app/main.py",
    "static/index.html",
    "data/employee_handbook.md", "data/product_faq.txt", "data/security_policy.pdf",
]

SPACE_README = """---
title: DocChat RAG
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: RAG chatbot with citations that says "I don't know"
---

# DocChat: RAG over documents

Ask questions about a fictional company's handbook, product FAQ and security policy.
Answers cite their sources, and off-topic questions get "I don't know".

Public demo: uploads are disabled and questions are rate-limited.
Source code and setup: https://github.com/M-ARHAM-KHAN-07/docchat-rag
"""


def main() -> None:
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("Usage: python -m scripts.deploy_space <hf-username>/<space-name>")
    space = sys.argv[1]
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        sys.exit(f"Missing files: {missing}")

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md",
                    repo_id=space, repo_type="space")
    for f in FILES:
        api.upload_file(path_or_fileobj=str(ROOT / f), path_in_repo=f, repo_id=space, repo_type="space")
        print("uploaded", f)
    print(f"\nDone. Add the secret LLM_API_KEY at https://huggingface.co/spaces/{space}/settings")
    print(f"Then open https://huggingface.co/spaces/{space} (first build takes a few minutes).")


if __name__ == "__main__":
    main()
