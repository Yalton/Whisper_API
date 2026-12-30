from contextlib import asynccontextmanager, suppress
import asyncio

from fastapi import FastAPI
from modules.routes import router as transcription_router
from modules.config import settings
from modules.transcription import (
    idle_eviction_loop,
    preload_model,
    purge_upload_directory,
)
import uvicorn


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Single process: nothing in flight yet, so anything left is from a
    # previous process that was killed mid-request.
    purge_upload_directory()
    # The port opens only after this, so a client never waits for a model load:
    # it is refused at once and can try another server.
    await asyncio.to_thread(preload_model)
    task = asyncio.create_task(idle_eviction_loop())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(lifespan=lifespan)
app.include_router(transcription_router)
uvicorn.run(app, host=settings.HOST, port=settings.PORT, log_level="info")
