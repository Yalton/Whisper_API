"""A client that hangs up must not cost a model pass.

Runs the real routes under uvicorn, with real connections that are closed and a
fake model that is slow, because an in-process test client cannot hang up.
"""
import http.client
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI

from modules import routes, transcription
from test_parakeet_onnx import speech, write_wav

PASS_SECONDS = 0.5


class SlowModel:
    """Both backends' model: counts passes, each taking PASS_SECONDS."""

    def __init__(self):
        self.passes = 0
        self.started = threading.Event()

    def _run(self):
        self.passes += 1
        self.started.set()
        time.sleep(PASS_SECONDS)

    def transcribe(self, audio, **kwargs):
        self._run()
        return [type("Hypothesis", (), {"text": "nemo", "timestamp": {}})()]

    def recognize(self, samples, sample_rate):
        self._run()
        return "onnx"


@pytest.fixture
def model(tmp_path, monkeypatch):
    fake = SlowModel()
    settings = transcription.settings
    monkeypatch.setattr(transcription, "_load_model", lambda backend: fake)
    monkeypatch.setattr(
        transcription, "_ffmpeg_to_mono_16k", lambda path, args: None
    )
    monkeypatch.setattr(transcription, "_audio_duration", lambda path: 3.0)
    monkeypatch.setattr(settings, "AUTH_TOKEN", "test-secret")
    monkeypatch.setattr(settings, "UPLOAD_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(settings, "PARAKEET_ONNX_MAX_PART_SECONDS", 10.0)
    transcription.reset_model_state()
    yield fake
    transcription.reset_model_state()


@pytest.fixture
def port(model):
    app = FastAPI()
    app.include_router(routes.router)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        number = probe.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=number, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield number
    server.should_exit = True
    thread.join(10)


def send(port, audio):
    """Upload a recording and return the connection, without waiting."""
    boundary = "part"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        'filename="phrase.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    ).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request(
        "POST",
        "/v1/audio/transcriptions",
        head + audio + f"\r\n--{boundary}--\r\n".encode(),
        {
            "Authorization": "Bearer test-secret",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    return connection


def text(connection):
    response = connection.getresponse()
    body = json.loads(response.read())
    assert response.status == 200, body
    return body["text"]


def test_dropped_requests_leave_the_parakeet_queue(port, model, tmp_path, monkeypatch):
    monkeypatch.setattr(transcription.settings, "ASR_ONLY_BACKEND", "parakeet")
    audio = write_wav(tmp_path / "a.wav", speech(3)).read_bytes()
    dropped = [send(port, audio)]
    assert model.started.wait(10)
    dropped += [send(port, audio) for _ in range(3)]
    time.sleep(PASS_SECONDS / 4)
    for connection in dropped:
        connection.close()
    start = time.monotonic()
    assert text(send(port, audio)) == "nemo"
    waited = time.monotonic() - start
    # The pass that had begun ends; the three that waited never start.
    assert model.passes == 2, f"{model.passes} passes, waited {waited:.1f} s"
    assert waited < 3 * PASS_SECONDS


def test_dropped_request_stops_between_onnx_parts(port, model, tmp_path, monkeypatch):
    monkeypatch.setattr(transcription.settings, "ASR_ONLY_BACKEND", "parakeet-onnx")
    audio = write_wav(tmp_path / "b.wav", speech(60)).read_bytes()
    connection = send(port, audio)
    assert model.started.wait(10)
    connection.close()
    time.sleep(4 * PASS_SECONDS)
    assert model.passes == 1


def test_dropped_request_stops_between_chunks(port, model, tmp_path, monkeypatch):
    monkeypatch.setattr(transcription.settings, "ASR_ONLY_BACKEND", "parakeet")
    monkeypatch.setattr(transcription, "_needs_chunking", lambda *args: True)

    def split(file_path, chunk_seconds, out_dir):
        paths = [tmp_path / f"chunk{i}.wav" for i in range(5)]
        for path in paths:
            path.write_bytes(b"")
        return [(3.0 * i, str(path)) for i, path in enumerate(paths)]

    monkeypatch.setattr(transcription, "_split_audio", split)
    connection = send(port, write_wav(tmp_path / "c.wav", speech(3)).read_bytes())
    assert model.started.wait(10)
    connection.close()
    time.sleep(4 * PASS_SECONDS)
    assert model.passes == 1
    assert not list(tmp_path.glob("chunks_*")), "the chunks were left behind"
