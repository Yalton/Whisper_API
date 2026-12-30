"""A client that hangs up must not cost a model pass.

Runs the real routes under uvicorn, with real connections that are closed,
because an in-process test client cannot hang up. The fake model's passes last
until the test releases them, and each step waits for the server to have seen
the one before, so the speed of the machine does not matter.
"""
import contextlib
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

# Only a hang reaches this; nothing is timed against it.
GIVE_UP_SECONDS = 60


def wait_for(condition):
    deadline = time.monotonic() + GIVE_UP_SECONDS
    while not condition():
        assert time.monotonic() < deadline, "gave up waiting"
        time.sleep(0.01)


class HeldModel:
    """Both backends' model: counts passes, each lasting until `release`."""

    def __init__(self):
        self.passes = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def _run(self):
        self.passes += 1
        self.started.set()
        assert self.release.wait(GIVE_UP_SECONDS)

    def transcribe(self, audio, **kwargs):
        self._run()
        return [type("Hypothesis", (), {"text": "nemo", "timestamp": {}})()]

    def recognize(self, samples, sample_rate):
        self._run()
        return "onnx"


@pytest.fixture
def model(tmp_path, monkeypatch):
    fake = HeldModel()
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
    fake.release.set()
    transcription.reset_model_state()


class Requests:
    """What the server knows of its requests, once their upload is read."""

    def __init__(self):
        self.dropped = []  # one function per request: has the client hung up?
        self.finished = 0


@pytest.fixture
def requests(monkeypatch):
    seen = Requests()
    watch = routes._watch_for_hang_up

    @contextlib.asynccontextmanager
    async def recorded(request):
        async with watch(request) as dropped:
            seen.dropped.append(dropped)
            try:
                yield dropped
            finally:
                seen.finished += 1

    monkeypatch.setattr(routes, "_watch_for_hang_up", recorded)
    return seen


@pytest.fixture
def port(model, requests):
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
    wait_for(lambda: server.started)
    yield number
    model.release.set()
    server.should_exit = True
    thread.join(10)


def send(port, audio):
    """Upload a recording and return the connection, without waiting."""
    boundary = "part"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        'filename="phrase.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    ).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=GIVE_UP_SECONDS)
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


def hang_up(connections, requests):
    """Close the connections and wait until the server has noticed each."""
    for connection in connections:
        connection.close()
    wait_for(lambda: all(dropped() for dropped in requests.dropped))


def test_dropped_requests_leave_the_parakeet_queue(
    port, model, requests, tmp_path, monkeypatch
):
    monkeypatch.setattr(transcription.settings, "ASR_ONLY_BACKEND", "parakeet")
    audio = write_wav(tmp_path / "a.wav", speech(3)).read_bytes()
    dropped = [send(port, audio)]
    wait_for(model.started.is_set)
    dropped += [send(port, audio) for _ in range(3)]
    wait_for(lambda: len(requests.dropped) == 4)
    hang_up(dropped, requests)
    kept = send(port, audio)
    wait_for(lambda: len(requests.dropped) == 5)
    model.release.set()
    assert text(kept) == "nemo"
    wait_for(lambda: requests.finished == 5)
    # The pass that had begun ends; the three that waited never start.
    assert model.passes == 2


def test_dropped_request_stops_between_onnx_parts(
    port, model, requests, tmp_path, monkeypatch
):
    monkeypatch.setattr(transcription.settings, "ASR_ONLY_BACKEND", "parakeet-onnx")
    audio = write_wav(tmp_path / "b.wav", speech(60)).read_bytes()
    connection = send(port, audio)
    wait_for(model.started.is_set)
    hang_up([connection], requests)
    model.release.set()
    wait_for(lambda: requests.finished == 1)
    assert model.passes == 1


def test_dropped_request_stops_between_chunks(
    port, model, requests, tmp_path, monkeypatch
):
    monkeypatch.setattr(transcription.settings, "ASR_ONLY_BACKEND", "parakeet")
    monkeypatch.setattr(transcription, "_needs_chunking", lambda *args: True)

    def split(file_path, chunk_seconds, out_dir):
        paths = [tmp_path / f"chunk{i}.wav" for i in range(5)]
        for path in paths:
            path.write_bytes(b"")
        return [(3.0 * i, str(path)) for i, path in enumerate(paths)]

    monkeypatch.setattr(transcription, "_split_audio", split)
    connection = send(port, write_wav(tmp_path / "c.wav", speech(3)).read_bytes())
    wait_for(model.started.is_set)
    hang_up([connection], requests)
    model.release.set()
    wait_for(lambda: requests.finished == 1)
    assert model.passes == 1
    assert not list(tmp_path.glob("chunks_*")), "the chunks were left behind"
