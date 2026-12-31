# Chatbot Voice Service

A standalone FastAPI service for Kokoro text-to-speech and speech-to-text, in one of two modes:

| `VOICE_MODE` | Text-to-speech | Speech-to-text | Runs on |
| --- | --- | --- | --- |
| `lightweight` (default) | Kokoro | GigaAM Multilingual v2 (int8) or TinyASR, streaming | CPU, no GPU attached |
| `quality` | Kokoro | NVIDIA Parakeet | GPU |

It does not read or depend on the chatbot-rust `.config.yml`.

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

### `WebSocket /v1/audio/transcriptions/stream`

Transcribes speech while it is being spoken. Lightweight mode only; in quality mode the handshake is refused.

The client sends binary messages of raw 16 kHz mono 16-bit little-endian PCM, split anywhere, then the text message `{"type":"finish"}`. The server sends `{"type":"delta","text":"..."}` with the text to append, as it is recognized (GigaAM: roughly every 0.64 s of speech; TinyASR: at a pause or the end), and ends with `{"type":"done","text":"..."}`, the whole transcript, or `{"type":"error"}`.

### `POST /v1/tts/kokoro/stream`

Streams Kokoro PCM sentence chunks. The JSON body takes `text` and optional `voice`.

```sh
curl http://127.0.0.1:5100/v1/tts/kokoro/stream \
  -H 'Content-Type: application/json' -d '{"text":"Hello there"}' --output speech.pcm
```

### `GET /health`

Returns service health and model-loaded flags.

## Environment

- `VOICE_MODE` (default `lightweight`; or `quality`)
- `TTS_PROVIDER` (default `kokoro`)
- `TTS_VOICE` (default `af_heart`)
- `STT_MODEL_ID` (default `nvidia/parakeet-tdt-0.6b-v2`; quality mode)
- `CUDA_VISIBLE_DEVICES` (default `0`; quality mode)
- `STT_MODEL` (default `gigaam`; or `tinyasr`; lightweight mode)
- `STT_LANGUAGE` (default `auto`; or a code such as `en`; lightweight mode). TinyASR does not detect the language: `auto` means `en`, the language of the model in the image.
- `VOICE_CPU_THREADS` (default `4`; lightweight mode)
- `STT_MODEL_DIR` (default `/app/models/<STT_MODEL>`; lightweight mode)

## Run with Docker Compose

```sh
docker compose up --build -d
docker compose logs -f voice-service
```

To change the mode, set it in `.env` next to `docker-compose.yml` and run the same command again:

```sh
VOICE_MODE=quality
```

`STT_MODEL` works the same way. The lightweight image holds both models. Word error rate and speed of the live path with two CPU threads, on 40 English clips of each kind:

| `STT_MODEL` | Read speech | Meetings | Earnings calls | Speed, live |
| --- | --- | --- | --- | --- |
| `gigaam` | 3.4% | 12.2% | 13.6% | 9–10x real time |
| `tinyasr` | 5.8% | 21.7% | 16.2% | 12–19x real time |

Lightweight mode uses about 3 GB of RAM. Its image build downloads the GigaAM checkpoint and exports it to int8 ONNX with `export_gigaam.py`, so the first build is slow and the finished image contains the model.

The Compose service binds `./data` and `./model_cache` in the project directory. Keep `./model_cache` on bulk storage; model downloads can take time on first startup.

## Run tests

```sh
python -m venv /path/to/voice-venv
/path/to/voice-venv/bin/pip install -r requirements-test.txt
/path/to/voice-venv/bin/python -m unittest discover -s tests -v
```

## Design

Settings resolve once per process from the environment in `src/settings.py` (lowercased `TTS_PROVIDER` default `kokoro`; `STT_MODEL_ID` default Parakeet ID; device `cpu` in lightweight mode, otherwise `cuda:{CUDA_VISIBLE_DEVICES}` verbatim, else `cuda:0`/`cpu`). `service.py` owns one lifespan-built `InferenceService` shared via `app.state` (Kokoro loads only for the kokoro provider, STT always; load failures propagate except Kokoro warmup/`torch.compile` warnings; explicit readiness). `main.py` builds apps through `create_app` with routes on a router; every route resolves the same lifespan-owned service.

`gigaam.py` runs GigaAM with numpy and ONNX Runtime alone. Audio is encoded once, in 640 ms blocks, with the encoder and decoder state carried between them, so text already sent is never revised. `tinyasr.py` calls TinyASR's C library through `ctypes` and returns only the words the library has committed; uploads go through the same live pass, which made fewer errors on meetings than the library's whole-file one. A streaming session holds its own state; sessions share the loaded model.

Streaming producers use a bounded four-item queue; consumer close/cancellation signals cooperative producer cancellation at sentence boundaries. Non-streaming Kokoro/STT jobs are tracked alongside streaming producers: a cancelled waiter does not interrupt inference or release its STT staging file, and the worker cleans up before delivering its result. Lifespan shutdown rejects new jobs and joins tracked streams and non-streaming jobs off-loop under one shared five-second deadline, retaining and warning about workers still alive. In-flight GPU inference cannot be forcibly stopped; GPU/device behavior is unmeasured.
