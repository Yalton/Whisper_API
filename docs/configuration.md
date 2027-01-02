# Configuration reference

Every setting is an environment variable; there is no configuration file.
When running with Docker, set them in a `.env` file beside
`docker-compose.yml` (see `.env.example`) or in the stack's environment.

## Server

| Variable | Meaning | Default |
| --- | --- | --- |
| `AUTH_TOKEN` | Token for authenticating to the API. Supply it as `Authorization: Bearer <token>`; the legacy raw-token header remains supported. Requests are refused (`503`) while this is unset. | none |
| `ASR_HOST` | Address to listen on. Use `127.0.0.1` to accept connections from this computer only. | `0.0.0.0` |
| `ASR_PORT` | Port to listen on. | `8000` |
| `ASR_IDLE_TIMEOUT` | Seconds before unused model weights are released. The next request reloads the model. A server that runs only `parakeet-onnx` always keeps its model. | `300` (`0` keeps models resident) |
| `ASR_CHUNK_SECONDS` | Audio longer than this is split into 16 kHz mono chunks and transcribed one chunk at a time, bounding memory per request. `0` disables splitting. | `1800` |

## Backend choice

| Variable | Meaning | Default |
| --- | --- | --- |
| `ASR_BACKEND` | `whisper`, `parakeet` or `parakeet-onnx`: the backend for requests whose `model` field names neither. | `whisper` |
| `ASR_ONLY_BACKEND` | When set, every request uses that backend and the `model` field is ignored. Use it to run a second instance that serves only Parakeet, so a client that sends OpenAI's default `whisper-1` never loads Whisper there. With `parakeet-onnx` the model loads at start, before the port opens. | empty |

The OpenAI-style `model` field picks the backend per request:

- `parakeet-onnx` uses Parakeet's ONNX form.
- `parakeet`, or any name containing it such as `nvidia/parakeet-tdt-0.6b-v3`,
  uses Parakeet.
- `whisper-1`, or a Whisper size such as `large-v3`, uses Whisper.
- Anything else, or no `model` field, uses `ASR_BACKEND`.

The response's `model` names the checkpoint that ran. Each model loads on its
first request and is released after `ASR_IDLE_TIMEOUT` seconds unused,
independently of the other, so both can be resident at once.

## Whisper

| Variable | Meaning | Default |
| --- | --- | --- |
| `WHISPER_MODEL_SIZE` | Model size, e.g. `tiny`, `base`, `small`, `medium`, `large`, `large-v3`, `large-v2`. | `base` (the Compose stack sets `large-v3`) |
| `COMPUTE_DEVICE` | `cuda` for GPU acceleration, `cpu` for the processor. | `cpu` |
| `WHISPER_BATCH_SIZE` | Above `0`, uses faster-whisper's batched pipeline, which splits audio on speech with Silero VAD and decodes that many segments per GPU batch. `0` keeps the sequential decoder. Batching is much faster but loses speech in fast commentary over video audio: on 180 s of a reaction stream it kept 408 of the 608 words the sequential decoder found. On one measured card, an hour of film audio took 24 s batched instead of 331 s sequential, peaking at about 7.5 GB of VRAM versus 4.5 GB. Keep `0` unless a caller only needs rough text. | `0` |

## Parakeet (NeMo, GPU)

| Variable | Meaning | Default |
| --- | --- | --- |
| `PARAKEET_MODEL` | NeMo checkpoint. `nvidia/parakeet-tdt-0.6b-v2` is English only. | `nvidia/parakeet-tdt-0.6b-v3` |
| `PARAKEET_CHUNK_SECONDS` | Parakeet transcribes at most 20 minutes in one pass, so it always splits longer audio into chunks of this length, or of `ASR_CHUNK_SECONDS` if that is shorter. Chunks are cut at fixed times, so a word spoken across a boundary can be split or lost. | `1200` |
| `PARAKEET_LOCAL_ATTENTION` | Limited-context attention window, in 80 ms frames each side. `0` restores full attention, which ran out of memory on a 20-minute chunk on a 24 GB card. | `256` |

Parakeet punctuates and capitalizes on its own and ignores `prompt`. It does
not report the language it heard: `language` echoes the request's `language`
field, or is `null` without one, and `language_probability` and word-level
`probability` are `null`. The language detection endpoint answers `400` for
Parakeet.

Whisper's `prompt` works as in the OpenAI API: the decoder continues in the
style of the text you give it. Without one, large-v3 can transcribe a whole
stream in lowercase with no punctuation, which leaves callers no sentence
boundaries.

## Parakeet ONNX (processor)

| Variable | Meaning | Default |
| --- | --- | --- |
| `PARAKEET_ONNX_PATH` | Folder with the ONNX files. Empty downloads them from Hugging Face, which needs the `huggingface_hub` package. | empty |
| `PARAKEET_ONNX_QUANTIZATION` | `int8` is small and fast; empty is full size. | `int8` |
| `PARAKEET_ONNX_THREADS` | Processor threads for one request. | `4` |
| `PARAKEET_ONNX_MAX_PART_SECONDS` | Longer audio is cut at its quietest moments into parts of at most this length, because the small model sometimes skips a passage in longer audio. `0` sends it whole. | `20` |

The `parakeet-onnx` backend has no word timestamps and answers a request for
them with `400`.

## Docker / GPU selection

| Variable | Meaning | Default |
| --- | --- | --- |
| `WHISPER_API_PORT` | Host port the Compose stack publishes. | `8001` |
| `NVIDIA_VISIBLE_DEVICES` | Which GPUs the container sees (`all`, `0`, `1`, ...). | `all` (set by the Compose file) |
| `NVIDIA_DRIVER_CAPABILITIES` | Set to `compute,utility` for CUDA. | `compute,utility` (set by the Compose file) |

Example `environment` section:

```yaml
environment:
  - ASR_BACKEND=whisper
  - WHISPER_MODEL_SIZE=large-v3
  - PARAKEET_MODEL=nvidia/parakeet-tdt-0.6b-v3
  - ASR_IDLE_TIMEOUT=300
  - COMPUTE_DEVICE=cuda
```

`GET /health` answers 200 when requests can be served. The interactive API
documentation (Swagger UI) is at `/docs`.