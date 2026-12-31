FROM python:3.12.13-slim AS test

WORKDIR /app

COPY requirements-test.txt .
RUN python -m pip install --no-cache-dir -r requirements-test.txt

COPY src/ ./src/
COPY tests/ ./tests/

FROM python:3.12.13-slim AS gigaam-export

WORKDIR /export

COPY requirements-export.txt .
RUN python -m pip install --no-cache-dir -r requirements-export.txt

RUN hf download ai-sage/GigaAM-Multilingual-v2 \
    --revision c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8 --local-dir checkpoint

COPY export_gigaam.py .
RUN python export_gigaam.py checkpoint gigaam

FROM python:3.12.13-slim AS lightweight

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model_cache \
    VOICE_MODE=lightweight

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lightweight.txt .
RUN python -m pip install --no-cache-dir -r requirements-lightweight.txt \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

COPY --from=gigaam-export /export/gigaam /app/models/gigaam
COPY src/ ./src/
COPY start.sh .

EXPOSE 5100

CMD ["bash", "./start.sh"]

FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be AS quality

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model_cache \
    TORCH_HOME=/app/model_cache \
    NEMO_CACHE_DIR=/app/model_cache/nemo \
    CUDA_DEVICE_ORDER=PCI_BUS_ID

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    sox \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --break-system-packages -r requirements.txt

# misaki[en] (Kokoro's G2P engine) requires spaCy's en_core_web_sm model.
# Bake it into the image so it's available offline at runtime.
RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install --break-system-packages \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

COPY src/ ./src/
COPY start.sh .
RUN chmod +x start.sh

ENV VOICE_MODE=quality

EXPOSE 5100

# Models are downloaded to /app/model_cache (host-mounted volume) at first startup.
# Subsequent starts skip downloading entirely.
CMD ["./start.sh"]
