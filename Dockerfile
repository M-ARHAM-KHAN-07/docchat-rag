# Container for the public demo (Hugging Face Spaces, Docker SDK) or any Docker host.
# Build:  docker build -t docchat .
# Run:    docker run -p 7860:7860 -e LLM_API_KEY=your_key docchat
FROM python:3.11-slim

# Spaces runs containers as user 1000; give it a home and own the app folder.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \
    DEMO_MODE=true RATE_LIMIT=20
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the embedding model at build time so the first request isn't slow.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])"

COPY --chown=user app ./app
COPY --chown=user static ./static
COPY --chown=user data/employee_handbook.md data/product_faq.txt data/security_policy.pdf ./data/

EXPOSE 7860
# The index is built from data/ on start-up (lifespan sync); LLM_API_KEY comes from a Space secret.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
