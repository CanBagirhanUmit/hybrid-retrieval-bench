# syntax=docker/dockerfile:1
FROM python:3.12-slim

# 0: BM25, demo mode and benchmark reports. 1: adds CPU-only PyTorch for the dense indexes.
ARG INSTALL_NEURAL=0

ENV PYTHONUNBUFFERED=1 \
    RETRIEVAL_ROOT=/app \
    RETRIEVAL_MODE=auto

# The home directory holds the Hugging Face cache when dense systems are served.
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY pyproject.toml ./
COPY src/ src/
# The cache mount keeps downloaded wheels between builds and out of the image. pip builds the
# project in /app/build, which is not needed once it is installed.
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$INSTALL_NEURAL" = "1" ]; then \
        pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu \
        && pip install ".[api,neural]"; \
    else \
        pip install ".[api]"; \
    fi \
    && rm -rf build

COPY configs/ configs/
COPY reports/data/ reports/data/

USER appuser
EXPOSE 8000

# Loading a large dataset takes longer than booting the demo, hence the start period.
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --start-interval=1s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "retrieval_bench.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
