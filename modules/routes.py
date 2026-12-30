from fastapi import APIRouter, File, UploadFile, HTTPException, Form, BackgroundTasks, Depends, Request
from typing import Optional, List
import asyncio
import contextlib
import os
import threading
import uuid
from pathlib import Path
from datetime import datetime
from .transcription import (
    RequestDropped,
    configured_model_name,
    detect_language,
    ready,
    resolve_backend,
    save_uploaded_file,
    transcribe_audio,
)
from .config import settings
from .utils import download_youtube_audio, get_auth_token


router = APIRouter()


def _remove_upload(file_path):
    if file_path and os.path.isfile(file_path):
        try:
            os.remove(file_path)
        except OSError:
            settings.logger.warning("Could not remove temporary upload %s", file_path)


def _refused(reason: NotImplementedError) -> HTTPException:
    """Log why the chosen backend cannot do what was asked; return the 400."""
    settings.logger.info("Refused the request: %s", reason)
    return HTTPException(status_code=400, detail=str(reason))


@contextlib.asynccontextmanager
async def _watch_for_hang_up(request: Request):
    """Yields a function that tells whether the client has hung up."""
    gone = threading.Event()

    async def watch():
        # The body is read by now, so the next message can only be this one.
        while (await request.receive())["type"] != "http.disconnect":
            pass
        gone.set()

    task = asyncio.create_task(watch())
    try:
        yield gone.is_set
    finally:
        task.cancel()


@router.get("/health", summary="Readiness", description="200 when requests can be served, 503 while the model that should be in memory is not.")
async def health():
    if not ready():
        raise HTTPException(status_code=503, detail="The model is not loaded")
    return {"status": "ok"}


@router.post("/v1/test/", summary="Test Endpoint", description="A simple test endpoint to check the API's responsiveness.")
async def test_api():
    try:
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        settings.logger.info(f"Current time: {current_time}")
        return {
            "message": "You hit the Whisper API, nice"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/v1/audio/language_detection/", summary="Language Detection endpoint", description="Endpoint to detect spoken langauge in provided clip or youtube video")
async def language_detection(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None), 
    model: Optional[str] = Form(default=None),
    authorization: str = Depends(get_auth_token)  # Add this line
):
    file_path = None
    if file:
        settings.logger.info(f"Received file for language detection: {file.filename}")
        safe_suffix = Path(file.filename or "audio").suffix[:16]
        file_path = os.path.join(
            settings.UPLOAD_DIRECTORY, f"{uuid.uuid4().hex}{safe_suffix}"
        )
        try:
            await save_uploaded_file(file, file_path)
        except BaseException:
            # A failed or cancelled save would otherwise leave a partial file.
            _remove_upload(file_path)
            raise
    elif youtube_url:
        settings.logger.info(f"Downloading YouTube video for language detection: {youtube_url}")
        file_path = download_youtube_audio(youtube_url, settings.UPLOAD_DIRECTORY)
    else:
        raise HTTPException(status_code=400, detail="Must provide either a file or a YouTube URL")

    try:
        language, probability = await detect_language(
            file_path, backend=resolve_backend(model)
        )
        return {
            "language": language,
            "probability": probability
        }
    except NotImplementedError as e:
        raise _refused(e)
    finally:
        _remove_upload(file_path)


@router.post("/v1/audio/transcriptions/", summary="Transcription endpoint", description="Endpoint to transcribe audio in provided clip or youtube video")
# OpenAI-compatible clients call the path without a trailing slash. Serve it
# directly instead of 307-redirecting, which would re-upload the audio body.
@router.post("/v1/audio/transcriptions", include_in_schema=False)
async def transcribe_upload_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None),
    timestamp_granularities: List[str] = Form(
        default=[], alias="timestamp_granularities[]"
    ),
    timestamp_granularities_legacy: Optional[str] = Form(
        default=None, alias="timestamp_granularities"
    ),
    response_format: Optional[str] = Form(default="raw_text"),
    # Picks the backend: `parakeet` (or any name containing it) for Parakeet,
    # `whisper-1` or a Whisper size for Whisper, anything else for ASR_BACKEND.
    model: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    # OpenAI-compatible: text that seeds the decoder's style, e.g. punctuation.
    prompt: Optional[str] = Form(default=None),
    authorization: str = Depends(get_auth_token)  # Add this line
):
    start_time = datetime.now()

    file_path = None
    if file:
        settings.logger.info(f"Received file for transcription: {file.filename}")
        safe_suffix = Path(file.filename or "audio").suffix[:16]
        file_path = os.path.join(
            settings.UPLOAD_DIRECTORY, f"{uuid.uuid4().hex}{safe_suffix}"
        )
        try:
            await save_uploaded_file(file, file_path)
        except BaseException:
            # A failed or cancelled save would otherwise leave a partial file.
            _remove_upload(file_path)
            raise
    elif youtube_url:
        file_path = download_youtube_audio(youtube_url, settings.UPLOAD_DIRECTORY)
    else:
        raise HTTPException(status_code=400, detail="Must provide either a file or a YouTube URL")

    file_name = file.filename if file else youtube_url

    try:
        granularities = set(timestamp_granularities)
        if timestamp_granularities_legacy:
            granularities.update(
                part.strip()
                for part in timestamp_granularities_legacy.split(",")
                if part.strip()
            )
        include_word_timestamps = "word" in granularities
        backend = resolve_backend(model)

        async with _watch_for_hang_up(request) as dropped:
            result = await transcribe_audio(
                file_path,
                include_word_timestamps=include_word_timestamps,
                language=language,
                prompt=prompt,
                backend=backend,
                dropped=dropped,
            )
        
        transcription_text = " ".join([segment.text for segment in result.segments])
        

        response_data = {
            "text": transcription_text,
            "task": "transcribe",
            "language": result.language,
            "duration": result.duration,
            "language_probability": result.language_probability,
            "filename": file_name,
            "model": configured_model_name(backend),
        }

        if response_format == "verbose_json":
            if "segment" in granularities or include_word_timestamps:
                response_data["segments"] = [
                    segment.model_dump() for segment in result.segments
                ]
            if include_word_timestamps:
                response_data["words"] = [
                    word
                    for segment in result.segments
                    for word in (segment.words or [])
                ]

        settings.logger.info(f"Transcription performed on audio sample of {result.duration} seconds took {(datetime.now() - start_time).total_seconds()} seconds.")
        return response_data

    except HTTPException as e:
        settings.logger.error(f"HTTP Exception: {e.detail}", exc_info=True)
        raise e
    except RequestDropped:
        settings.logger.info("The client hung up; stopped the transcription")
        # Nobody receives this; 499 is the usual code for it in access logs.
        raise HTTPException(status_code=499, detail="The client hung up")
    except NotImplementedError as e:
        raise _refused(e)
    except Exception as e:
        settings.logger.error(f"Unhandled exception: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        _remove_upload(file_path)
