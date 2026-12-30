"""The parakeet-onnx backend: Parakeet on a plain processor, for dictation.

A fake model stands in for onnx-asr. The audio, the splitting and the HTTP
route are real, and the WAV path is checked to run without ffmpeg.
"""

import os
import wave

os.environ.setdefault("AUTH_TOKEN", "test-secret")

import pytest

np = pytest.importorskip("numpy")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules import parakeet_onnx, routes, transcription
from modules.config import settings

RATE = parakeet_onnx.SAMPLE_RATE


class FakeOnnxModel:
    def __init__(self):
        self.lengths = []

    def recognize(self, samples, sample_rate):
        assert sample_rate == RATE
        assert samples.dtype == np.float32
        self.lengths.append(len(samples) / RATE)
        return f" Part {len(self.lengths)}. "


def speech(seconds, pauses=()):
    """Noise standing in for speech, silent for 0.5 s from each pause."""
    samples = np.random.default_rng(0).integers(-8000, 8000, int(seconds * RATE))
    for at in pauses:
        samples[int(at * RATE) : int((at + 0.5) * RATE)] = 0
    return samples.astype(np.int16)


def write_wav(path, samples, rate=RATE, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return path


@pytest.fixture
def model(tmp_path, monkeypatch):
    fake = FakeOnnxModel()
    monkeypatch.setattr(parakeet_onnx, "load", lambda: fake)
    monkeypatch.setattr(settings, "ASR_ONLY_BACKEND", "parakeet-onnx")
    monkeypatch.setattr(settings, "AUTH_TOKEN", "test-secret")
    monkeypatch.setattr(settings, "UPLOAD_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(settings, "PARAKEET_ONNX_MAX_PART_SECONDS", 10.0)
    transcription.reset_model_state()
    yield fake
    transcription.reset_model_state()


@pytest.fixture
def client(model):
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def post(client, path, **data):
    with open(path, "rb") as audio:
        return client.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer test-secret"},
            files={"file": ("phrase.wav", audio, "audio/wav")},
            data={"model": "whisper-1", "response_format": "json", **data},
        )


def test_dictation_wav_needs_no_ffmpeg(client, model, tmp_path, monkeypatch):
    def no_subprocess(*args, **kwargs):
        raise AssertionError("a plain WAV must not start a process")

    monkeypatch.setattr(parakeet_onnx.subprocess, "run", no_subprocess)
    response = post(client, write_wav(tmp_path / "a.wav", speech(3)))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "Part 1."
    assert body["duration"] == 3.0
    assert body["model"] == parakeet_onnx.MODEL
    assert model.lengths == [3.0]


@pytest.mark.parametrize("declared", [0, 0xFFFFFFFF])
def test_wav_with_a_wrong_length_is_read_whole(client, model, tmp_path, declared):
    """A program that streams a WAV cannot fill in its length afterwards."""
    path = write_wav(tmp_path / "s.wav", speech(3))
    audio = bytearray(path.read_bytes())
    assert audio[36:40] == b"data"
    audio[40:44] = declared.to_bytes(4, "little")
    path.write_bytes(audio)
    response = post(client, path)
    assert response.json()["text"] == "Part 1."
    assert response.json()["duration"] == 3.0
    assert model.lengths == [3.0]


@pytest.mark.skipif(
    transcription.shutil.which("ffmpeg") is None, reason="needs ffmpeg"
)
def test_other_audio_is_converted(client, model, tmp_path):
    stereo = np.repeat(np.zeros(44100 * 2, dtype=np.int16), 2)
    path = write_wav(tmp_path / "b.wav", stereo, rate=44100, channels=2)
    assert post(client, path).status_code == 200
    assert model.lengths == [pytest.approx(2.0, abs=0.01)]


def test_long_audio_is_cut_in_its_pauses(client, model, tmp_path):
    samples = speech(24, pauses=(7, 15))
    response = post(client, write_wav(tmp_path / "c.wav", samples))
    assert response.json()["text"] == "Part 1. Part 2. Part 3."
    assert sum(model.lengths) == pytest.approx(24)
    first, second, _ = model.lengths
    assert 7 <= first <= 7.5
    assert 15 <= first + second <= 15.5


@pytest.mark.parametrize("seconds", [10, 10.01, 12.5, 33.3])
def test_parts_cover_everything_and_stay_in_the_limit(seconds):
    samples = speech(seconds).astype(np.float32)
    parts = parakeet_onnx.split_at_pauses(samples, 10)
    assert parts[0][0] == 0 and parts[-1][1] == len(samples)
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    assert all((end - start) <= 10 * RATE for start, end in parts)
    if len(parts) > 1:
        assert all((end - start) >= 2.5 * RATE for start, end in parts)


def test_zero_disables_splitting():
    samples = speech(30).astype(np.float32)
    assert parakeet_onnx.split_at_pauses(samples, 0) == [(0, len(samples))]


def test_almost_empty_audio_gives_no_text(client, model, tmp_path):
    response = post(client, write_wav(tmp_path / "d.wav", speech(0.05)))
    assert response.status_code == 200
    assert response.json()["text"] == ""
    assert model.lengths == []


def refusals(caplog):
    return [r.getMessage() for r in caplog.records if "Refused" in r.getMessage()]


def test_word_timestamps_are_refused(client, tmp_path, caplog):
    caplog.set_level("INFO")
    response = post(
        client, write_wav(tmp_path / "e.wav", speech(1)),
        **{"timestamp_granularities[]": "word"},
    )
    assert response.status_code == 400
    assert "word timestamps" in response.json()["detail"]
    assert refusals(caplog) == ["Refused the request: " + response.json()["detail"]]


def test_language_detection_is_refused(client, tmp_path, caplog):
    caplog.set_level("INFO")
    with open(write_wav(tmp_path / "l.wav", speech(1)), "rb") as audio:
        response = client.post(
            "/v1/audio/language_detection/",
            headers={"Authorization": "Bearer test-secret"},
            files={"file": ("phrase.wav", audio, "audio/wav")},
        )
    assert response.status_code == 400
    assert refusals(caplog) == ["Refused the request: " + response.json()["detail"]]


def test_model_name_selects_the_backend(monkeypatch):
    monkeypatch.setattr(settings, "ASR_ONLY_BACKEND", "")
    monkeypatch.setattr(parakeet_onnx, "installed", lambda: True)
    assert transcription.resolve_backend("parakeet-onnx") == "parakeet-onnx"
    assert transcription.resolve_backend(parakeet_onnx.MODEL) == "parakeet-onnx"
    assert transcription.resolve_backend("parakeet") == "parakeet"
    assert transcription.resolve_backend("nvidia/parakeet-tdt-0.6b-v3") == "parakeet"


def test_onnx_names_reach_nemo_where_onnx_is_not_installed(monkeypatch):
    monkeypatch.setattr(settings, "ASR_ONLY_BACKEND", "")
    monkeypatch.setattr(parakeet_onnx.importlib.util, "find_spec", lambda name: None)
    assert transcription.resolve_backend("parakeet-onnx") == "parakeet"
    assert transcription.resolve_backend(parakeet_onnx.MODEL) == "parakeet"


def test_preloaded_model_is_never_released(client):
    transcription.preload_model()
    later = transcription.now() + 24 * 3600
    assert not transcription.maybe_evict_idle_model(300, now=later)
    assert client.get("/health").status_code == 200


def test_health_follows_the_model_of_an_onnx_only_server(client):
    assert client.get("/health").status_code == 503
    transcription.preload_model()
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_other_servers_load_on_demand_and_are_ready(client, monkeypatch):
    monkeypatch.setattr(settings, "ASR_ONLY_BACKEND", "parakeet")
    transcription.preload_model()
    assert not transcription.model_is_loaded("parakeet")
    assert client.get("/health").status_code == 200
