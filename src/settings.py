"""Voice-service settings resolved once at startup.

``VOICE_MODE`` selects ``"lightweight"`` (default: Kokoro and a streaming
speech-to-text model on the CPU) or ``"quality"`` (Kokoro and Parakeet on the GPU). Lightweight mode
never probes CUDA and always resolves ``device`` to ``"cpu"``; it reads
``STT_MODEL`` (``"gigaam"``, the default, or ``"tinyasr"``), ``STT_MODEL_DIR``,
``STT_LANGUAGE`` and ``VOICE_CPU_THREADS``. TinyASR cannot detect the language,
so ``auto`` means English there.

``tts_provider`` comes from ``TTS_PROVIDER`` (lowercased, default
``"kokoro"``); ``default_voice`` comes from ``TTS_VOICE`` (default
``"af_heart"``). ``STT_MODEL_ID`` defaults to
``nvidia/parakeet-tdt-0.6b-v2``; ``device`` is ``cuda:{CUDA_VISIBLE_DEVICES}``
when CUDA is available, else ``cuda:0`` or ``cpu``. Sample rates: Kokoro
24000, Parakeet 16000. No torch/numpy/FastAPI imports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

DEFAULT_TTS_PROVIDER = "kokoro"
DEFAULT_VOICE = "af_heart"
DEFAULT_STT_MODEL_ID = "nvidia/parakeet-tdt-0.6b-v2"
MODE_QUALITY = "quality"
MODE_LIGHTWEIGHT = "lightweight"
STT_GIGAAM = "gigaam"
STT_TINYASR = "tinyasr"
LIGHTWEIGHT_STT_MODEL_ID = "ai-sage/GigaAM-Multilingual-v2"
LIGHTWEIGHT_STT_MODEL_IDS = {
    STT_GIGAAM: LIGHTWEIGHT_STT_MODEL_ID,
    STT_TINYASR: "dkaraush/tinyasr",
}
STT_MODELS_ROOT = "/app/models"
DEFAULT_STT_MODEL_DIR = f"{STT_MODELS_ROOT}/{STT_GIGAAM}"
DEFAULT_STT_LANGUAGE = "auto"
DEFAULT_CPU_THREADS = 4
KOKORO_SAMPLE_RATE = 24000
PARAKEET_SAMPLE_RATE = 16000


def _default_cuda_available() -> bool:
    """CUDA probe without importing torch at module load.

    False when torch is not installed (CPU test seam); any other probe
    failure propagates instead of silently resolving to ``"cpu"``.
    """
    try:
        import torch  # type: ignore
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_device(
    env: Optional[Mapping[str, str]] = None,
    cuda_available: Optional[Callable[[], bool]] = None,
) -> str:
    """Resolve the inference device string, preserving historical semantics.

    Given CUDA availability and the environment, when CUDA is available and
    ``CUDA_VISIBLE_DEVICES`` is present then the device is
    ``f"cuda:{CUDA_VISIBLE_DEVICES}"`` (value verbatim); when CUDA is
    available without the variable then ``"cuda:0"``; otherwise ``"cpu"``.
    """
    mapping: Mapping[str, str] = env if env is not None else os.environ
    available = cuda_available() if cuda_available is not None else _default_cuda_available()
    if available and "CUDA_VISIBLE_DEVICES" in mapping:
        return f"cuda:{mapping['CUDA_VISIBLE_DEVICES']}"
    return "cuda:0" if available else "cpu"


@dataclass(frozen=True)
class VoiceSettings:
    """One explicitly resolved settings value per voice-service process."""

    device: str
    stt_model_id: str
    tts_provider: str
    default_voice: str = DEFAULT_VOICE
    kokoro_sample_rate: int = KOKORO_SAMPLE_RATE
    parakeet_sample_rate: int = PARAKEET_SAMPLE_RATE
    mode: str = MODE_QUALITY
    stt_model: str = STT_GIGAAM
    stt_model_dir: str = DEFAULT_STT_MODEL_DIR
    stt_language: str = DEFAULT_STT_LANGUAGE
    cpu_threads: int = DEFAULT_CPU_THREADS


def resolve_settings(
    env: Optional[Mapping[str, str]] = None,
    cuda_available: Optional[Callable[[], bool]] = None,
) -> VoiceSettings:
    """Resolve settings explicitly at startup (no import-time side effects).

    ``env`` defaults to ``os.environ``; ``cuda_available`` defaults to a
    guarded torch probe.
    """
    mapping: Mapping[str, str] = env if env is not None else os.environ
    tts_provider = str(mapping.get("TTS_PROVIDER", DEFAULT_TTS_PROVIDER)).lower()
    default_voice = str(mapping.get("TTS_VOICE", DEFAULT_VOICE))
    mode = str(mapping.get("VOICE_MODE", MODE_LIGHTWEIGHT)).lower()
    if mode == MODE_LIGHTWEIGHT:
        cpu_threads = int(mapping.get("VOICE_CPU_THREADS", DEFAULT_CPU_THREADS))
        if cpu_threads < 1:
            raise ValueError("VOICE_CPU_THREADS must be at least 1")
        stt_model = str(mapping.get("STT_MODEL", STT_GIGAAM)).lower()
        if stt_model not in LIGHTWEIGHT_STT_MODEL_IDS:
            raise ValueError(
                f"STT_MODEL must be {STT_GIGAAM!r} or {STT_TINYASR!r}, not {stt_model!r}"
            )
        stt_language = str(mapping.get("STT_LANGUAGE", DEFAULT_STT_LANGUAGE)).lower()
        if stt_model == STT_TINYASR and stt_language == "auto":
            stt_language = "en"
        return VoiceSettings(
            device="cpu",
            stt_model_id=LIGHTWEIGHT_STT_MODEL_IDS[stt_model],
            tts_provider=tts_provider,
            default_voice=default_voice,
            mode=mode,
            stt_model=stt_model,
            stt_model_dir=str(
                mapping.get("STT_MODEL_DIR", f"{STT_MODELS_ROOT}/{stt_model}")
            ),
            stt_language=stt_language,
            cpu_threads=cpu_threads,
        )
    if mode != MODE_QUALITY:
        raise ValueError(
            f"VOICE_MODE must be {MODE_QUALITY!r} or {MODE_LIGHTWEIGHT!r}, not {mode!r}"
        )
    stt_model_id = str(mapping.get("STT_MODEL_ID", DEFAULT_STT_MODEL_ID))
    device = resolve_device(mapping, cuda_available)
    return VoiceSettings(
        device=device,
        stt_model_id=stt_model_id,
        tts_provider=tts_provider,
        default_voice=default_voice,
        mode=mode,
    )
