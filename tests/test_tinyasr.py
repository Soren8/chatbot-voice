"""TinyASR adapter behaviour over a fake C library (numpy only)."""

import gc
import json
import os
import tempfile
import unittest
import wave

import numpy as np

from src.tinyasr import TinyAsr


def _words(*texts):
    return [{"text": text, "start": 0.0, "end": 0.1} for text in texts]


def _commit(*texts):
    return {"type": "commit", "words": _words(*texts)}


class FakeLibrary:
    """Answers each push, then finish, with the next scripted event list."""

    def __init__(self, script=(), error=None):
        self.script = list(script)
        self.error = error
        self.audio = []
        self.languages = []
        self.freed = []
        self.opened = 0

    def _next_events(self):
        return json.dumps(self.script.pop(0) if self.script else []).encode()

    def tinyasr_session_new(self, model, language, clock, beam, low_cpu, error, size):
        self.languages.append(language)
        if self.error:
            error.value = self.error
            return None
        self.opened += 1
        return self.opened

    def tinyasr_session_push(self, session, pointer, count):
        self.audio += [pointer[i] for i in range(count)]
        return self._next_events()

    def tinyasr_session_finish(self, session):
        return self._next_events()

    def tinyasr_session_free(self, session):
        self.freed.append(session)


PCM = np.array([0, 16384, -32768], "<i2").tobytes()


class TestStreaming(unittest.TestCase):
    def test_only_committed_words_are_returned_and_they_append(self):
        library = FakeLibrary([
            [{"type": "partial", "open": _words("hay"), "tail": []}],
            [_commit("hey", "you"), {"type": "eou", "at": 1.0, "p": 0.9}],
            [_commit("there.")],
        ])
        stream = TinyAsr(library, 1, "en").open_stream()

        self.assertEqual(stream.feed(PCM), "")
        self.assertEqual(stream.feed(PCM), "hey you")
        self.assertEqual(stream.finish(), " there.")

    def test_joined_words_are_written_without_a_space(self):
        joined = {"type": "commit", "words": [{"text": "%", "join": True}]}
        stream = TinyAsr(FakeLibrary([[_commit("50")], [joined]]), 1, "en").open_stream()

        self.assertEqual(stream.feed(PCM) + stream.finish(), "50%")

    def test_samples_split_across_messages_arrive_intact(self):
        library = FakeLibrary()
        stream = TinyAsr(library, 1, "en").open_stream()
        for byte in PCM:
            stream.feed(bytes([byte]))

        self.assertEqual(library.audio, [0.0, 0.5, -1.0])

    def test_an_abandoned_stream_frees_its_session(self):
        library = FakeLibrary()
        stream = TinyAsr(library, 1, "en").open_stream()
        stream.feed(PCM)
        self.assertEqual(library.freed, [])
        del stream
        gc.collect()

        self.assertEqual(library.freed, [1])

    def test_a_refused_session_raises_the_library_reason(self):
        model = TinyAsr(FakeLibrary(error=b"no language xx"), 1, "xx")

        with self.assertRaisesRegex(ValueError, "no language xx"):
            model.open_stream()


class TestFiles(unittest.TestCase):
    def test_wav_files_are_transcribed_whole(self):
        handle, path = tempfile.mkstemp(suffix=".wav")
        os.close(handle)
        self.addCleanup(os.unlink, path)
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(PCM)
        library = FakeLibrary([[_commit("hey", "you")], [_commit("there.")]])

        self.assertEqual(TinyAsr(library, 1, "en").transcribe([path]), ["hey you there."])
        self.assertEqual(library.audio, [0.0, 0.5, -1.0])
        self.assertEqual(library.languages, [b"en"])


if __name__ == "__main__":
    unittest.main()
