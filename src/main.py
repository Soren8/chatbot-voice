"""FastAPI voice service — TTS (Kokoro) and STT (Parakeet or GigaAM).

``create_app`` builds the app; ``lifespan`` resolves settings, takes the
owned ``InferenceService``, and loads it — including factory-injected test
services, so tests exercise the same startup path and failure. Every route
uses ``request.app.state.inference_service``. Startup load failures propagate
and the app never starts degraded. HTTP shapes: non-streaming TTS returns
400/500 with ``audio/pcm`` + ``X-Sample-Rate``; streaming TTS
returns 400 before streaming starts, and a mid-stream failure ends the stream
after the status is sent. STT returns 400/422/500 with WAV staging owned by the service worker through its actual exit; health reports
the owned service's flags. Streaming uses a service-owned daemon thread per
request with a bounded queue (``STREAM_BUFFER_SIZE`` backpressure): consumer
close/cancel signals the producer at the next sentence boundary, and
lifespan teardown cancels active streams and joins streams and jobs
off the event loop under one deadline, then rejects new work.
In-flight GPU inference for the current sentence or call cannot be
interrupted (cooperative boundary).
"""

import asyncio
import json
import logging
from contextlib import aclosing, asynccontextmanager

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .audio_utils import webm_to_wav_bytes
from .service import InferenceService
from .settings import VoiceSettings, resolve_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    pending_service: InferenceService | None = app.state.pending_service
    pending_settings: VoiceSettings | None = app.state.pending_settings
    if pending_service is not None:
        service = pending_service
        settings = pending_settings or service.settings
    else:
        settings = pending_settings or resolve_settings()
        service = InferenceService(settings)
    service.load_models()
    app.state.voice_settings = settings
    app.state.inference_service = service
    try:
        yield
    finally:
        await service.aclose()


def create_app(
    settings: VoiceSettings | None = None,
    inference_service: InferenceService | None = None,
    audio_converter=None,
) -> FastAPI:
    """Build one voice-service app with lifespan-owned inference state."""
    app = FastAPI(title="Voice Service", lifespan=lifespan)
    app.state.pending_settings = settings
    app.state.pending_service = inference_service
    app.state.audio_converter = audio_converter or webm_to_wav_bytes
    app.include_router(router)
    return app


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health")
def health(request: Request):
    service: InferenceService = request.app.state.inference_service
    readiness = service.readiness()
    return {
        "status": "ok",
        "kokoro_loaded": readiness["kokoro_loaded"],
        "stt_loaded": readiness["stt_loaded"],
    }


# ── Kokoro TTS ────────────────────────────────────────────────────────────────

class AudioSpeechRequest(BaseModel):
    model: str
    input: str
    voice: str | None = None
    response_format: str = "pcm"


@router.post("/v1/audio/speech")
async def audio_speech(req: AudioSpeechRequest, request: Request):
    if not req.input.strip():
        raise HTTPException(status_code=400, detail="text is required")
    if req.response_format != "pcm":
        raise HTTPException(status_code=400, detail="response_format must be pcm")

    service: InferenceService = request.app.state.inference_service
    voice_settings: VoiceSettings = request.app.state.voice_settings
    voice = req.voice or voice_settings.default_voice
    logger.info("OpenAI audio speech request model=%s voice=%s", req.model, voice)
    try:
        pcm, sr = await service.synthesize_kokoro_async(
            text=req.input,
            voice=voice,
        )
    except Exception as exc:
        logger.exception("Kokoro TTS synthesis failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return Response(
        content=pcm,
        media_type="audio/pcm",
        headers={"X-Sample-Rate": str(sr)},
    )


class KokoroTtsRequest(BaseModel):
    text: str
    voice: str = "af_heart"


@router.post("/v1/tts/kokoro/stream")
async def kokoro_tts_stream(req: KokoroTtsRequest, request: Request):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text is required")

    service: InferenceService = request.app.state.inference_service

    async def generator():
        try:
            async with aclosing(
                service.synthesize_kokoro_stream(
                    text=req.text,
                    voice=req.voice,
                )
            ) as stream:
                async for chunk in stream:
                    yield chunk
        except Exception as exc:
            logger.exception("Kokoro TTS stream failed")
            raise HTTPException(status_code=500, detail=str(exc))

    sr = service.kokoro_sample_rate()
    return StreamingResponse(
        generator(),
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(sr)},
    )


# ── STT ───────────────────────────────────────────────────────────────────────

@router.post("/v1/audio/transcriptions")
async def transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="audio file is empty")

    service: InferenceService = request.app.state.inference_service
    converter = request.app.state.audio_converter

    # Convert any ffmpeg-compatible format to 16 kHz WAV for Parakeet. The
    # ffmpeg subprocess and staging write run off the event loop so other
    # requests (including streaming TTS) keep flowing.
    try:
        wav_bytes = await asyncio.to_thread(
            converter, raw, target_sr=service.settings.parakeet_sample_rate
        )
    except Exception as exc:
        logger.exception("Audio conversion failed")
        raise HTTPException(status_code=422, detail=f"Audio conversion failed: {exc}")

    try:
        text = await service.transcribe_wav_async(wav_bytes)
    except Exception as exc:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return {"text": text}


@router.websocket("/v1/audio/transcriptions/stream")
async def transcriptions_stream(websocket: WebSocket):
    """Transcribe audio while it arrives.

    The client sends binary messages of 16 kHz mono little-endian PCM16, then
    the text message ``{"type":"finish"}``. The service answers with
    ``{"type":"delta","text":...}`` as words complete, and last with
    ``{"type":"done","text":...}`` (the whole transcript) or
    ``{"type":"error"}``. The handshake is refused when the loaded STT model
    cannot stream.
    """
    service: InferenceService = websocket.app.state.inference_service
    if not service.stt_streaming:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    transcript = ""
    try:
        stream = await service.open_stt_stream()
        finished = False
        while not finished:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            pcm = message.get("bytes")
            if pcm is not None:
                text = await service.feed_stt_stream(stream, pcm)
            elif json.loads(message["text"]).get("type") == "finish":
                text = await service.finish_stt_stream(stream)
                finished = True
            else:
                raise ValueError("unknown message type")
            transcript += text
            if text:
                await websocket.send_json({"type": "delta", "text": text})
        await websocket.send_json({"type": "done", "text": transcript.strip()})
        await websocket.close()
    except WebSocketDisconnect:
        return
    except Exception:
        logger.exception("Streaming transcription failed")
        try:
            await websocket.send_json({"type": "error"})
            await websocket.close(code=1011)
        except (RuntimeError, WebSocketDisconnect):
            pass


# Production app: constructed after all routes are registered so
# include_router picks up the full shipped surface (uvicorn src.main:app).
app = create_app()
