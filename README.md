# Chatbot Voice Service

A standalone FastAPI service for Kokoro text-to-speech and NVIDIA Parakeet speech-to-text. It does not read or depend on the chatbot-rust `.config.yml`.

## API

### `POST /v1/audio/speech`

OpenAI audio speech-compatible JSON request. `model` and `input` are required; `voice` defaults to `TTS_VOICE` (`af_heart`), and `response_format` defaults to `pcm` (the only supported format). Returns raw PCM (`audio/pcm`) with `X-Sample-Rate`.

```sh
curl http://127.0.0.1:5100/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello there","voice":"af_heart","response_format":"pcm"}' \
  --output speech.pcm
```

### `POST /v1/audio/transcriptions`

Multipart upload with a `file` and optional `model`; returns `{"text":"..."}`.

```sh
curl http://127.0.0.1:5100/v1/audio/transcriptions \
  -F 'file=@recording.webm' -F 'model=parakeet'
```

### `POST /v1/tts/kokoro/stream`

Streams Kokoro PCM sentence chunks. The JSON body takes `text` and optional `voice`.

```sh
curl http://127.0.0.1:5100/v1/tts/kokoro/stream \
  -H 'Content-Type: application/json' -d '{"text":"Hello there"}' --output speech.pcm
```

### `GET /health`

Returns service health and model-loaded flags.

## Environment

- `TTS_PROVIDER` (default `kokoro`)
- `TTS_VOICE` (default `af_heart`)
- `STT_MODEL_ID` (default `nvidia/parakeet-tdt-0.6b-v2`)
- `CUDA_VISIBLE_DEVICES` (default `0`)

## Run with Docker Compose

```sh
docker compose up --build -d
docker compose logs -f voice-service
```

The Compose service binds `./data` and `./model_cache` in the project directory. Keep `./model_cache` on bulk storage; model downloads can take time on first startup.

## Run tests

```sh
python -m venv /path/to/voice-venv
/path/to/voice-venv/bin/pip install -r requirements-test.txt
/path/to/voice-venv/bin/python -m unittest discover -s tests -v
```

## Design

Settings resolve once per process from the environment in `src/settings.py` (lowercased `TTS_PROVIDER` default `kokoro`; `STT_MODEL_ID` default Parakeet ID; device `cuda:{CUDA_VISIBLE_DEVICES}` verbatim, else `cuda:0`/`cpu`). `service.py` owns one lifespan-built `InferenceService` shared via `app.state` (Kokoro loads only for the kokoro provider, STT always; load failures propagate except Kokoro warmup/`torch.compile` warnings; explicit readiness). `main.py` builds apps through `create_app` with routes on a router; every route resolves the same lifespan-owned service.

Streaming producers use a bounded four-item queue; consumer close/cancellation signals cooperative producer cancellation at sentence boundaries. Non-streaming Kokoro/STT jobs are tracked alongside streaming producers: a cancelled waiter does not interrupt inference or release its STT staging file, and the worker cleans up before delivering its result. Lifespan shutdown rejects new jobs and joins tracked streams and non-streaming jobs off-loop under one shared five-second deadline, retaining and warning about workers still alive. In-flight GPU inference cannot be forcibly stopped; GPU/device behavior is unmeasured.
