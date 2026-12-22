# Stage the allowlisted context with python deploy/cloud/stage.py first.
FROM python:3.14.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 \
    ATLAS_CLOUD_DB=/state/cloud.db
WORKDIR /app
RUN groupadd --gid 10001 atlas && \
    useradd --uid 10001 --gid atlas --no-create-home --shell /usr/sbin/nologin atlas && \
    install -d -m 0700 -o atlas -g atlas /state
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && \
    python -m pip check
COPY cloud.py logging.json ./
COPY atlas_cloud/ ./atlas_cloud/
COPY rag_agent/ ./rag_agent/
COPY ranking_models/ ./ranking_models/
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/ready', timeout=4).close()"]
CMD ["python","-m","uvicorn","atlas_cloud.app:factory","--factory","--host","0.0.0.0","--port","8080","--workers","1","--no-proxy-headers","--no-access-log","--log-config","logging.json"]
