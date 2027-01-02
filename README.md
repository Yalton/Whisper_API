# Whisper API

Self-hosted speech-to-text HTTP API that transcribes audio files and YouTube
videos through an OpenAI-style endpoint, running Whisper or NVIDIA Parakeet on
your own machine.

![The API's Swagger UI, listing the health, language detection and transcription endpoints](docs/img/swagger-ui.png)

## Who it is for

You want transcription that stays on your own hardware — for your own tools,
scripts or dictation — through a small HTTP API that any OpenAI-style client
can call. One server can serve both backends and pick one per request:
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), the mature
default, or [NVIDIA Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
a fast model for English and 24 other European languages.

This is speech-to-text only; there is no text-to-speech. When not to use it:
if you only transcribe the occasional file, a desktop transcription app or the
Whisper command line directly is simpler than running a server; and if you
need a hosted service with an uptime promise, a cloud API is the right tool.

## Quick start

The processor-only path needs no graphics card, no PyTorch and no root. It
needs Python 3.12 or newer and [ffmpeg](https://ffmpeg.org/) for uploads that
are not 16 kHz mono WAV. Run it from a clone of this repository:

```sh
git clone https://github.com/Yalton/Whisper_API.git
cd Whisper_API
python3 -m venv .venv
.venv/bin/pip install -r requirements-onnx.txt huggingface_hub
AUTH_TOKEN=$(openssl rand -hex 32) ASR_ONLY_BACKEND=parakeet-onnx \
  .venv/bin/python main.py
```

The Parakeet model (about 660 MB) downloads on the first start; the port opens
once it is loaded, around 10 seconds later. Check it with:

```sh
curl http://127.0.0.1:8000/health
```

> [!TIP]
> With an NVIDIA card and Docker, run the full image instead: copy
> `.env.example` to `.env`, set `AUTH_TOKEN` in it, then
> `docker compose up -d --build`. The Compose stack listens on host port
> `8001` (override with `WHISPER_API_PORT`) and its Swagger UI is at
> `http://localhost:8001/docs`.

### On a processor, as a user service

To run the processor-only form as a systemd user service that starts at every
login, restricted to this computer, follow
[docs/user-service.md](docs/user-service.md).

### Connect a client

Point any OpenAI-compatible speech client at
`http://127.0.0.1:8000/v1/` with your `AUTH_TOKEN` as the API key. The
transcription route also accepts the raw token in the `Authorization` header
without the `Bearer` prefix.

## An example

Transcribing a spoken clip (verified end to end; the sample was synthesized
with `espeak-ng`):

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions/ \
  -H "Authorization: Bearer $AUTH_TOKEN" \
  -F "file=@speech.wav"
```

```json
{
  "text": "The quick brown fox jumps over the lazy dog. Speech to text turns spoken words into words you can read.",
  "task": "transcribe",
  "language": null,
  "duration": 7.663125,
  "language_probability": null,
  "filename": "speech16k.wav",
  "model": "nemo-parakeet-tdt-0.6b-v3"
}
```

A YouTube video works the same way, with `youtube_url` instead of `file`
(verified end to end). This needs `yt-dlp`, which the full install includes
but the processor-only one does not — add it with
`.venv/bin/pip install yt-dlp` if you use this route there:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions/ \
  -H "Authorization: Bearer $AUTH_TOKEN" \
  -F "youtube_url=https://www.youtube.com/watch?v=jNQXAC9IVRw"
```

```json
{
  "text": "Alright, so here we are, one of the uh elephants. Um cool thing about these guys is b is that they have really, really, really long um fronts. And that's that's cool. And that's pretty much all there is to say.",
  "task": "transcribe",
  "language": null,
  "duration": 19.0055625
}
```

The OpenAI-style `model` field picks the backend per request (`whisper-1` or
any Whisper size for Whisper; `parakeet` or `parakeet-onnx` for Parakeet).
Timestamps at segment or word granularity are available with
`timestamp_granularities` and `response_format=verbose_json`.

## Configuration

Everything is set through environment variables; there is no configuration
file. The knobs people actually set:

| Variable | Meaning | Default |
| --- | --- | --- |
| `AUTH_TOKEN` | Bearer token for the API | none (requests are refused without it) |
| `ASR_HOST`, `ASR_PORT` | Listen address and port | `0.0.0.0`, `8000` |
| `ASR_BACKEND` | Backend for requests that name none | `whisper` |
| `ASR_ONLY_BACKEND` | Pin every request to one backend | empty (per-request choice) |
| `WHISPER_MODEL_SIZE` | Whisper model size | `base` (the Compose stack uses `large-v3`) |
| `COMPUTE_DEVICE` | `cuda` or `cpu` | `cpu` |
| `ASR_IDLE_TIMEOUT` | Seconds before an unused model is released | `300` |

Full reference for every variable, including the Parakeet and batching
knobs: [docs/configuration.md](docs/configuration.md).

## Status and known limits

Working and in daily use; the API surface is small and stable. Sharp edges:

- Parakeet punctuates and capitalizes on its own, ignores the `prompt`
  field, and does not report the language it heard (`language` echoes your
  request, or is `null`).
- The `parakeet-onnx` backend has no word timestamps and answers a request
  for them with `400`; the language detection endpoint also answers `400`
  for Parakeet.
- Long audio is cut into chunks at fixed times, so a word spoken across a
  chunk boundary can be split or lost.
- Whisper's batched decoding (`WHISPER_BATCH_SIZE`) is much faster but loses
  speech in fast commentary over video audio; it is off by default.

## Development

```sh
pip install -r requirements-dev.txt
pytest -q
```

Deploying the container stack, including recreating a second stack that
shares the checkout: [docs/deploy.md](docs/deploy.md).

## License

MIT. See [LICENSE.txt](LICENSE.txt).