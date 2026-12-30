"""NVIDIA Parakeet exported to ONNX, run on the processor.

onnx-asr runs the exported model on onnxruntime. Unlike NeMo it needs no
PyTorch, holds about 1 GB and takes several requests at once.
"""

import importlib.util
import os
import subprocess
import wave
from typing import Callable

from .config import settings
from .models import TranscriptionResult, TranscriptionSegment

MODEL = "nemo-parakeet-tdt-0.6b-v3"
SAMPLE_RATE = 16000
# Loudness is compared over this long a stretch when looking for a pause.
_PAUSE_SECONDS = 0.3
_FRAME_SECONDS = 0.02
# The model has nothing to say about less audio than this, and can fail on it.
_SHORTEST_SECONDS = 0.1


def installed() -> bool:
    """Whether this server has the package; the graphics card image has not."""
    return importlib.util.find_spec("onnx_asr") is not None


def load():
    import numpy as np
    import onnx_asr
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = settings.PARAKEET_ONNX_THREADS
    options.inter_op_num_threads = 1
    model = onnx_asr.load_model(
        MODEL,
        settings.PARAKEET_ONNX_PATH or None,
        quantization=settings.PARAKEET_ONNX_QUANTIZATION or None,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    # The first pass allocates its working memory; do that before a request.
    model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    return model


def _find_samples(path: str) -> tuple[int, int] | None:
    """Where a 16 kHz mono 16-bit WAV holds its samples: (first byte, size).

    None for any other file. The size comes from the header, but a WAV written
    to a pipe can declare a wrong length there: the file's end limits it, and a
    declared length of 0 means everything up to that end.
    """
    with open(path, "rb") as file:
        try:
            reader = wave.open(file, "rb")
        except (wave.Error, EOFError):
            return None
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (
            SAMPLE_RATE, 1, 2
        ):
            return None
        # wave.open stops reading where the samples begin.
        start = file.tell()
        available = os.path.getsize(path) - start
        size = min(reader.getnframes() * 2 or available, available)
        return start, size - size % 2


def wav_duration(path: str) -> float | None:
    """Seconds of audio in a 16 kHz mono 16-bit WAV; None for anything else."""
    found = _find_samples(path)
    return None if found is None else found[1] // 2 / SAMPLE_RATE


def _read_samples(path: str):
    import numpy as np

    found = _find_samples(path)
    if found is not None:
        start, size = found
        with open(path, "rb") as file:
            file.seek(start)
            raw = file.read(size)
    else:
        raw = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
            capture_output=True, check=True,
        ).stdout
    raw = raw[: len(raw) - len(raw) % 2]
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768


def split_at_pauses(samples, max_seconds: float) -> list[tuple[int, int]]:
    """Cut audio into parts of at most max_seconds, each at a quiet moment.

    Every cut falls in the quietest stretch of the part's second half, so it
    lands between words whenever the speaker paused there. Returns
    (start, end) sample positions that cover the audio without gaps.
    """
    import numpy as np

    limit = int(max_seconds * SAMPLE_RATE)
    parts = []
    start = 0
    if limit > 0:
        frame = int(_FRAME_SECONDS * SAMPLE_RATE)
        width = int(_PAUSE_SECONDS / _FRAME_SECONDS)
        while len(samples) - start > limit:
            low = start + limit // 2
            # Leave the last part at least a quarter long, not a stray word.
            high = min(start + limit, len(samples) - limit // 4)
            window = samples[low:high]
            window = window[: len(window) // frame * frame].reshape(-1, frame)
            loudness = np.convolve(
                (window**2).mean(axis=1), np.ones(width) / width, "valid"
            )
            cut = low + (int(loudness.argmin()) + width // 2) * frame
            parts.append((start, cut))
            start = cut
    parts.append((start, len(samples)))
    return parts


def transcribe(
    model, path: str, language: str | None, stop_if_dropped: Callable[[], None]
) -> TranscriptionResult:
    """Transcribe part by part; stop_if_dropped raises to end it before a part."""
    samples = _read_samples(path)
    segments = []
    for start, end in split_at_pauses(
        samples, settings.PARAKEET_ONNX_MAX_PART_SECONDS
    ):
        if end - start < _SHORTEST_SECONDS * SAMPLE_RATE:
            continue
        stop_if_dropped()
        text = model.recognize(samples[start:end], sample_rate=SAMPLE_RATE).strip()
        if text:
            segments.append(
                TranscriptionSegment(
                    start=start / SAMPLE_RATE, end=end / SAMPLE_RATE, text=text
                )
            )
    # Parakeet does not report the language it heard, so echo the caller's.
    return TranscriptionResult(
        segments=segments,
        language=language,
        language_probability=None,
        duration=len(samples) / SAMPLE_RATE,
    )
