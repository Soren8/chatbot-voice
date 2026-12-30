"""Streaming GigaAM behaviour over fake ONNX sessions (numpy only)."""

import os
import tempfile
import unittest
import wave

import numpy as np

from src.gigaam import CHUNK_FRAMES, CHUNK_MELS, HOP, N_FFT, GigaAm, log_mel

BLOCK_SAMPLES = (CHUNK_MELS - 1) * HOP + N_FFT


class FakeTokenizer:
    """One token per UTF-8 byte, so a character can span tokens."""

    def __len__(self):
        return 256

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8", errors="replace")


class FakeFrontend:
    def __init__(self):
        self.lengths = []
        self.features = []

    def run(self, _, inputs):
        count = int(inputs["feature_lengths"][0])
        self.lengths.append(count)
        self.features.append(inputs["features"][0, :, :count].copy())
        return [inputs["features"], np.array([-(-count // 4)]), inputs["front_0"]]


class FakeEncoder:
    """Emits the scripted bytes of each block, one per frame, then blanks."""

    def __init__(self, script):
        self.script = list(script)
        self.blocks = 0
        self.positions = []
        self.language = None

    def run(self, _, inputs):
        self.positions.append(int(inputs["position"][0]))
        self.language = int(inputs["language_vector"][0].argmax())
        encoded = np.full((1, 1, CHUNK_FRAMES), 256, np.float32)
        text = self.script[self.blocks] if self.blocks < len(self.script) else b""
        encoded[0, 0, : len(text)] = list(text)
        self.blocks += 1
        return [
            encoded, inputs["feature_lengths"], inputs["position"] + CHUNK_FRAMES,
            inputs["cache_valid"], inputs["cache_0"],
        ]


class FakeDecoder:
    def run(self, _, inputs):
        out = np.full((1, 1, 320), inputs["x"][0, 0], np.float32)
        return [out, inputs["hi"], inputs["ci"]]


class FakeJoint:
    """Blank once the current frame's token was the last one emitted."""

    def __init__(self, always=None):
        self.always = always

    def run(self, _, inputs):
        wanted = inputs["enc"][0, 0].astype(int)
        if self.always is not None:
            wanted[:] = self.always
        elif wanted[0] == int(inputs["dec"][0, 0, 0]):
            wanted[0] = 256
        return [np.eye(257, dtype=np.float32)[wanted][None, :, None]]


def _model(script=(), joint=None, language="en"):
    return GigaAm(
        frontend=FakeFrontend(),
        encoder=FakeEncoder(script),
        decoder=FakeDecoder(),
        joint=joint or FakeJoint(),
        tokenizer=FakeTokenizer(),
        frontend_states=[(1, 2)],
        encoder_states=[(1, 3)],
        language=language,
    )


def _pcm(samples, seed=0):
    noise = np.random.default_rng(seed).integers(-9000, 9000, samples)
    return noise.astype("<i2").tobytes()


class TestStreaming(unittest.TestCase):
    def test_text_arrives_as_soon_as_a_block_is_complete(self):
        stream = _model([b"hey ", b"you"]).open_stream()

        self.assertEqual(stream.feed(_pcm(BLOCK_SAMPLES - 1)), "")
        self.assertEqual(stream.feed(_pcm(1)), "hey ")
        self.assertEqual(stream.feed(_pcm(CHUNK_MELS * HOP)), "you")

    def test_finish_transcribes_the_partial_block_at_its_true_length(self):
        model = _model([b"ab", b"cd"])
        stream = model.open_stream()
        stream.feed(_pcm(BLOCK_SAMPLES + 8 * HOP))

        self.assertEqual(stream.finish(), "cd")
        self.assertEqual(model.frontend.lengths, [CHUNK_MELS, 8])
        self.assertEqual(model.encoder.positions, [0, CHUNK_FRAMES])

    def test_finish_without_audio_is_empty(self):
        model = _model([b"ab"])

        self.assertEqual(model.open_stream().finish(), "")
        self.assertEqual(model.encoder.blocks, 0)

    def test_message_boundaries_do_not_change_the_features(self):
        pcm = _pcm(BLOCK_SAMPLES * 2)
        whole, split = _model(), _model()
        stream = whole.open_stream()
        stream.feed(pcm)
        stream.finish()
        stream = split.open_stream()
        for start in range(0, len(pcm), 777):
            stream.feed(pcm[start : start + 777])
        stream.finish()

        expected, _ = log_mel(np.frombuffer(pcm, "<i2").astype(np.float32) / 32768)
        for model in (whole, split):
            np.testing.assert_allclose(
                np.concatenate(model.frontend.features, axis=1), expected, rtol=1e-5, atol=1e-6
            )

    def test_a_character_split_across_blocks_is_withheld_until_complete(self):
        euro = "€".encode()
        stream = _model([b"a" + euro[:1], euro[1:]]).open_stream()

        self.assertEqual(stream.feed(_pcm(BLOCK_SAMPLES)), "a")
        self.assertEqual(stream.feed(_pcm(CHUNK_MELS * HOP)), "€")

    def test_a_frame_emits_at_most_three_symbols(self):
        stream = _model(joint=FakeJoint(always=ord("x"))).open_stream()

        self.assertEqual(stream.feed(_pcm(BLOCK_SAMPLES)), "x" * 3 * CHUNK_FRAMES)

    def test_streams_of_one_model_are_independent(self):
        model = _model([b"one", b"two"])
        first, second = model.open_stream(), model.open_stream()

        self.assertEqual(first.feed(_pcm(BLOCK_SAMPLES)), "one")
        self.assertEqual(second.feed(_pcm(BLOCK_SAMPLES)), "two")
        self.assertEqual(model.encoder.positions, [0, 0])


class TestModel(unittest.TestCase):
    def test_language_selects_its_slot_and_unknown_is_refused(self):
        model = _model(language="de")
        model.open_stream().feed(_pcm(BLOCK_SAMPLES))

        self.assertEqual(model.encoder.language, 16)
        with self.assertRaisesRegex(ValueError, "unknown STT language 'xx'"):
            _model(language="xx")

    def _wav(self, rate):
        handle, path = tempfile.mkstemp(suffix=".wav")
        os.close(handle)
        self.addCleanup(os.unlink, path)
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(_pcm(BLOCK_SAMPLES + 12 * HOP))
        return path

    def test_wav_files_are_transcribed_whole(self):
        self.assertEqual(
            _model([b"hey ", b"you"]).transcribe([self._wav(16000)]), ["hey you"]
        )

    def test_wav_at_another_rate_is_refused(self):
        with self.assertRaisesRegex(ValueError, "16 kHz mono"):
            _model().transcribe([self._wav(8000)])


if __name__ == "__main__":
    unittest.main()
