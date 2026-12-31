"""Streaming TinyASR speech-to-text on the CPU, through its C library.

One ``TinyAsr`` holds the shared model; each ``TinyAsrStream`` owns the state
of one utterance, so concurrent streams are independent. Audio is 16 kHz mono.
Only words the library has committed are returned, so text is never revised.
"""

from __future__ import annotations

import ctypes
import json
import weakref
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .audio_utils import read_wav_pcm

DEFAULT_BEAM = 0
LOW_CPU = 1
ERROR_BYTES = 512


def _declare(library: Any) -> Any:
    handle, text, size = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
    samples, count = ctypes.POINTER(ctypes.c_float), ctypes.c_uint32
    for name, result, arguments in (
        ("tinyasr_load_file", handle, [text, text, text, size]),
        ("tinyasr_set_threads", None, [handle, count]),
        ("tinyasr_session_new", handle, [handle, text, handle, count, ctypes.c_int, text, size]),
        ("tinyasr_session_push", text, [handle, samples, size]),
        ("tinyasr_session_finish", text, [handle]),
        ("tinyasr_session_free", None, [handle]),
    ):
        function = getattr(library, name)
        function.restype = result
        function.argtypes = arguments
    return library


def _samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, "<i2").astype(np.float32) / 32768


def _pointer(samples: np.ndarray) -> Any:
    return samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _join(words: Iterable[dict]) -> str:
    return "".join(("" if word.get("join") else " ") + word["text"] for word in words)


class TinyAsr:
    """Loaded library, model and language, shared by every stream."""

    def __init__(self, library: Any, model: Any, language: str) -> None:
        self.library = library
        self.model = model
        self.language = language.encode()

    @classmethod
    def load(cls, directory: str, *, threads: int, language: str) -> "TinyAsr":
        root = Path(directory)
        library = _declare(ctypes.CDLL(str(root / "libtinyasr.so")))
        error = ctypes.create_string_buffer(ERROR_BYTES)
        model = library.tinyasr_load_file(
            str(root / "model.tzf").encode(),
            str(root / "silero_vad.onnx").encode(),
            error,
            ERROR_BYTES,
        )
        if not model:
            raise RuntimeError(f"cannot load TinyASR: {error.value.decode()}")
        library.tinyasr_set_threads(model, threads)
        return cls(library, model, language)

    def open_stream(self) -> "TinyAsrStream":
        return TinyAsrStream(self)

    def transcribe(self, paths: Sequence[str]) -> list[str]:
        """Transcribe 16 kHz mono 16-bit WAV files."""
        texts = []
        for path in paths:
            stream = self.open_stream()
            texts.append(stream.feed(read_wav_pcm(path)) + stream.finish())
        return texts


class TinyAsrStream:
    """One utterance. Not thread-safe; callers feed it sequentially."""

    def __init__(self, model: TinyAsr) -> None:
        self._model = model
        self._odd_byte = b""
        self._started = False
        error = ctypes.create_string_buffer(ERROR_BYTES)
        self._session = model.library.tinyasr_session_new(
            model.model, model.language, None, DEFAULT_BEAM, LOW_CPU, error, ERROR_BYTES
        )
        if not self._session:
            raise ValueError(f"TinyASR: {error.value.decode()}")
        weakref.finalize(self, model.library.tinyasr_session_free, self._session)

    def feed(self, pcm: bytes) -> str:
        """Add 16-bit little-endian PCM; return the text it completed, if any."""
        pcm = self._odd_byte + pcm
        even = len(pcm) & ~1
        self._odd_byte = pcm[even:]
        samples = _samples(pcm[:even])
        return self._committed(
            self._model.library.tinyasr_session_push(
                self._session, _pointer(samples), len(samples)
            )
        )

    def finish(self) -> str:
        """Return the remaining text."""
        return self._committed(self._model.library.tinyasr_session_finish(self._session))

    def _committed(self, events: Optional[bytes]) -> str:
        text = _join(
            word
            for event in json.loads(events or b"[]")
            if event["type"] == "commit"
            for word in event["words"]
        )
        if text and not self._started:
            self._started = True
            text = text.lstrip()
        return text
