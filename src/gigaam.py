"""Streaming GigaAM Multilingual v2 speech-to-text on the CPU (ONNX, no torch).

``export_gigaam.py`` writes the model directory this reads. One ``GigaAm``
holds the shared sessions; each ``GigaAmStream`` owns the state of one
utterance, so concurrent streams are independent. Audio is 16 kHz mono. The
encoder takes fixed 640 ms blocks, so text arrives at most one block plus one
encoder step (~65 ms) after it is spoken.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 320
HOP = 160
N_MELS = 64
CHUNK_FRAMES = 16  # encoder frames of 40 ms
MEL_PER_FRAME = 4
CHUNK_MELS = CHUNK_FRAMES * MEL_PER_FRAME
MAX_SYMBOLS_PER_FRAME = 3
PREDICTOR_WIDTH = 320
LANGUAGE_SLOTS = 32
LANGUAGES = (
    "auto", "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka",
    "hy", "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt",
)


def _mel_filterbank() -> np.ndarray:
    top = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
    points = 700 * (10 ** (np.linspace(0, top, N_MELS + 2) / 2595) - 1)
    slopes = points[:, None] - np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)[None]
    widths = np.diff(points)[:, None]
    rising = -slopes[:-2] / widths[:-1]
    falling = slopes[2:] / widths[1:]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


_FILTERBANK = _mel_filterbank()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def log_mel(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return log-mel frames ``(64, n)`` and the samples the next frame needs."""
    count = max(0, (len(samples) - N_FFT) // HOP + 1)
    if not count:
        return np.zeros((N_MELS, 0), np.float32), samples
    frames = np.lib.stride_tricks.sliding_window_view(samples, N_FFT)[::HOP][:count]
    power = np.abs(np.fft.rfft(frames * _WINDOW, axis=1)).astype(np.float32) ** 2
    return np.log(np.clip(_FILTERBANK @ power.T, 1e-9, 1e9)), samples[count * HOP :]


def _zeros(shapes: Sequence[Sequence[int]]) -> list[np.ndarray]:
    return [np.zeros(shape, np.float32) for shape in shapes]


class GigaAm:
    """Loaded ONNX sessions, tokenizer and language, shared by every stream."""

    def __init__(
        self,
        *,
        frontend: Any,
        encoder: Any,
        decoder: Any,
        joint: Any,
        tokenizer: Any,
        frontend_states: Sequence[Sequence[int]],
        encoder_states: Sequence[Sequence[int]],
        language: str = "auto",
    ) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"unknown STT language {language!r}; use one of {LANGUAGES}")
        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder
        self.joint = joint
        self.tokenizer = tokenizer
        self.blank = len(tokenizer)
        self.frontend_states = frontend_states
        self.encoder_states = encoder_states
        self.language_vector = np.zeros((1, LANGUAGE_SLOTS), np.float32)
        self.language_vector[0, LANGUAGES.index(language)] = 1

    @classmethod
    def load(cls, directory: str, *, threads: int, language: str) -> "GigaAm":
        import onnxruntime as ort  # type: ignore
        from sentencepiece import SentencePieceProcessor  # type: ignore

        root = Path(directory)

        def session(name: str, session_threads: int) -> Any:
            options = ort.SessionOptions()
            options.intra_op_num_threads = session_threads
            options.log_severity_level = 3
            # Idle workers sleep instead of burning CPU between audio blocks.
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(
                str(root / name), options, providers=["CPUExecutionProvider"]
            )

        states = json.loads((root / "states.json").read_text())
        return cls(
            frontend=session("frontend.onnx", 1),
            encoder=session("encoder.int8.onnx", threads),
            decoder=session("decoder.onnx", 1),
            joint=session("joint.onnx", 1),
            tokenizer=SentencePieceProcessor(str(root / "tokenizer.model")),
            frontend_states=states["frontend"],
            encoder_states=states["encoder"],
            language=language,
        )

    def open_stream(self) -> "GigaAmStream":
        return GigaAmStream(self)

    def transcribe(self, paths: Sequence[str]) -> list[str]:
        """Transcribe 16 kHz mono 16-bit WAV files."""
        texts = []
        for path in paths:
            with wave.open(path, "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
                    SAMPLE_RATE, 1, 2,
                ):
                    raise ValueError("audio must be 16 kHz mono 16-bit WAV")
                pcm = wav.readframes(wav.getnframes())
            stream = self.open_stream()
            texts.append(stream.feed(pcm) + stream.finish())
        return texts


class GigaAmStream:
    """One utterance. Not thread-safe; callers feed it sequentially."""

    def __init__(self, model: GigaAm) -> None:
        self._model = model
        self._odd_byte = b""
        self._samples = np.zeros(0, np.float32)
        self._mels = np.zeros((N_MELS, 0), np.float32)
        self._frontend = _zeros(model.frontend_states)
        self._encoder = _zeros(model.encoder_states)
        self._position = np.zeros(1, np.int64)
        self._valid = np.zeros(1, np.int64)
        self._tokens: list[int] = []
        self._published = 0
        self._state = _zeros([(1, 1, PREDICTOR_WIDTH)] * 2)
        self._predict(model.blank)

    def feed(self, pcm: bytes) -> str:
        """Add 16-bit little-endian PCM; return the text it completed, if any."""
        pcm = self._odd_byte + pcm
        even = len(pcm) & ~1
        self._odd_byte = pcm[even:]
        samples = np.frombuffer(pcm[:even], "<i2").astype(np.float32) / 32768
        mels, self._samples = log_mel(np.concatenate([self._samples, samples]))
        self._mels = np.concatenate([self._mels, mels], axis=1)
        while self._mels.shape[1] >= CHUNK_MELS:
            self._run_chunk()
        return self._new_text(final=False)

    def finish(self) -> str:
        """Transcribe the partial last block and return the remaining text."""
        if self._mels.shape[1]:
            self._run_chunk()
        return self._new_text(final=True)

    def _run_chunk(self) -> None:
        model = self._model
        count = min(CHUNK_MELS, self._mels.shape[1])
        features = np.zeros((1, N_MELS, CHUNK_MELS), np.float32)
        features[0, :, :count] = self._mels[:, :count]
        self._mels = self._mels[:, count:]
        hidden, lengths, *self._frontend = model.frontend.run(
            None,
            {
                "features": features,
                "feature_lengths": np.array([count]),
                **{f"front_{i}": state for i, state in enumerate(self._frontend)},
            },
        )
        encoded, lengths, self._position, self._valid, *self._encoder = model.encoder.run(
            None,
            {
                "features": hidden,
                "feature_lengths": lengths,
                "context_frames": np.array([CHUNK_FRAMES]),
                "position": self._position,
                "cache_valid": self._valid,
                "language_vector": model.language_vector,
                **{f"cache_{i}": state for i, state in enumerate(self._encoder)},
            },
        )
        self._decode(encoded[:, :, : int(lengths[0])])

    def _decode(self, encoded: np.ndarray) -> None:
        """Greedy RNN-T: score all remaining frames, jump to the next token."""
        frame = repeats = 0
        while frame < encoded.shape[2]:
            scores = self._model.joint.run(
                None, {"enc": encoded[:, :, frame:], "dec": self._prediction}
            )[0][0, :, 0]
            labels = scores.argmax(-1)
            spoken = np.flatnonzero(labels != self._model.blank)
            if not len(spoken):
                return
            skip = int(spoken[0])
            frame += skip
            repeats = 1 if skip else repeats + 1
            token = int(labels[skip])
            self._tokens.append(token)
            self._state = self._next_state
            self._predict(token)
            if repeats == MAX_SYMBOLS_PER_FRAME:
                frame += 1
                repeats = 0

    def _predict(self, token: int) -> None:
        prediction, hidden, cell = self._model.decoder.run(
            None,
            {"x": np.array([[token]]), "hi": self._state[0], "ci": self._state[1]},
        )
        self._prediction = prediction.transpose(0, 2, 1)
        self._next_state = [hidden, cell]

    def _new_text(self, *, final: bool) -> str:
        text = self._model.tokenizer.decode(self._tokens)
        if not final:
            # A character split across tokens decodes to U+FFFD until complete.
            text = text.rstrip("\ufffd")
        new = text[self._published :]
        self._published += len(new)
        return new
