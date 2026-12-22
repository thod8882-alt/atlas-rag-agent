# Atlas public demo for a Hugging Face Docker Space (free CPU: 2 vCPU, 16 GB RAM).
# Build context: the folder made by deploy/build_bundle.py, never the repository itself.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ATLAS_DEMO=1 \
    EMBEDDING_MODEL=bge-m3 \
    ANSWER_LLM=gemini \
    ATLAS_RERANK=true \
    ATLAS_CROSS_ENCODER=true \
    ATLAS_GUARD=on \
    OMP_NUM_THREADS=2 \
    PORT=7860

# Hugging Face runs Spaces as user 1000.
RUN useradd --create-home --uid 1000 user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt requirements-bge.txt ./
RUN pip install --no-cache-dir -r requirements-bge.txt

USER user

# Models first, so code changes don't download 1.1 GB again. Pinned revisions, sha256-checked.
COPY --chown=user download_model.py ./
COPY --chown=user rag_agent/__init__.py rag_agent/config.py rag_agent/
COPY --chown=user rag_agent/ranking/reranker_base.json rag_agent/ranking/
RUN python download_model.py --model bge-m3 && python download_model.py --model bge-reranker

COPY --chown=user . .
# The calibrated decline threshold for the cross-encoder (no private data: scores and counts only).
RUN cp models/bge-reranker/atlas-threshold.json output/models/bge-reranker/ \
    && python -m rag_agent.web.demo prepare \
    && python -m rag_agent.web.demo index

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '7860'), timeout=4)"
CMD ["sh", "start.sh"]
