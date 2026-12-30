"""Streaming transcription WebSocket over real app lifespans and fakes."""

import unittest

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.main import create_app
from src.service import InferenceService
from src.settings import VoiceSettings

PATH = "/v1/audio/transcriptions/stream"


class FakeStream:
    def __init__(self):
        self.fed = []

    def feed(self, pcm):
        self.fed.append(pcm)
        if pcm == b"boom":
            raise RuntimeError("secret detail")
        return pcm.decode()

    def finish(self):
        return "end "


class StreamingModel:
    def __init__(self):
        self.streams = []

    def open_stream(self):
        self.streams.append(FakeStream())
        return self.streams[-1]

    def transcribe(self, paths):
        return ["file"]


class FileModel:
    def transcribe(self, paths):
        return ["file"]


def _client(model):
    service = InferenceService(
        VoiceSettings(device="cpu", stt_model_id="test/stt", tts_provider="none"),
        stt_factory=lambda model_id: model,
    )
    return service, TestClient(create_app(inference_service=service))


class TestTranscriptionStream(unittest.TestCase):
    def test_deltas_arrive_before_finish_and_done_carries_the_whole_text(self):
        service, client = _client(StreamingModel())
        with client, client.websocket_connect(PATH) as ws:
            ws.send_bytes(b"hello ")
            self.assertEqual(ws.receive_json(), {"type": "delta", "text": "hello "})
            ws.send_bytes(b"")
            ws.send_bytes(b"there ")
            self.assertEqual(ws.receive_json(), {"type": "delta", "text": "there "})
            ws.send_json({"type": "finish"})
            self.assertEqual(ws.receive_json(), {"type": "delta", "text": "end "})
            self.assertEqual(
                ws.receive_json(), {"type": "done", "text": "hello there end"}
            )
            with self.assertRaises(WebSocketDisconnect) as closed:
                ws.receive_json()
        self.assertEqual(closed.exception.code, 1000)
        self.assertEqual(service.active_job_count(), 0)

    def test_each_connection_has_its_own_stream(self):
        model = StreamingModel()
        _, client = _client(model)
        with client:
            with client.websocket_connect(PATH) as one, client.websocket_connect(PATH) as two:
                one.send_bytes(b"a")
                two.send_bytes(b"b")
                self.assertEqual(one.receive_json()["text"], "a")
                self.assertEqual(two.receive_json()["text"], "b")
        self.assertEqual([s.fed for s in model.streams], [[b"a"], [b"b"]])

    def test_failure_reports_an_error_without_detail(self):
        _, client = _client(StreamingModel())
        with client, self.assertLogs("src.main", level="ERROR"):
            with client.websocket_connect(PATH) as ws:
                ws.send_bytes(b"boom")
                self.assertEqual(ws.receive_json(), {"type": "error"})

    def test_unknown_control_message_is_an_error(self):
        _, client = _client(StreamingModel())
        with client, self.assertLogs("src.main", level="ERROR"):
            with client.websocket_connect(PATH) as ws:
                ws.send_json({"type": "other"})
                self.assertEqual(ws.receive_json(), {"type": "error"})

    def test_a_model_that_cannot_stream_refuses_the_handshake(self):
        _, client = _client(FileModel())
        with client:
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect(PATH):
                    pass


if __name__ == "__main__":
    unittest.main()
