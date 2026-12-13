"""HTTP API: POST /transcribe, GET /health.

Run with: uvicorn app.main:create_app --factory
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from faster_whisper.tokenizer import _LANGUAGE_CODES

from .audio import InvalidChannels, parse_channels, to_srt
from .config import Settings
from .engine import AudioTooLong, Engine, InvalidAudio, Options, WhisperEngine, probe_duration
from .logging_setup import setup_logging

log = logging.getLogger("ivrit_service")

BEAM_SIZE_MAX = 10
HOTWORDS_MAX_CHARS = 1000
COPY_CHUNK = 1024 * 1024
# Multipart framing and form fields on top of the file itself.
MULTIPART_SLACK_BYTES = 64 * 1024


class ApiError(Exception):
    def __init__(self, status: int, code: str, detail: str, headers: dict | None = None):
        self.status, self.code, self.detail, self.headers = status, code, detail, headers


class ModelState:
    def __init__(self):
        self.status = "loading"  # loading | ready | error
        self.error: str | None = None
        self.loaded_at: float | None = None


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or Settings()
    engine = engine or WhisperEngine(settings)
    state = ModelState()
    started = time.monotonic()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcribe")
    pending = 0  # requests waiting for or holding the worker

    def load_model() -> None:
        t0 = time.monotonic()
        log.info("model_load_start", extra={"fields": {"model": settings.model_id, "revision": settings.model_revision}})
        try:
            engine.load()
        except Exception as exc:  # reported through /health, never crashes the process
            state.status, state.error = "error", f"{type(exc).__name__}: {exc}"
            log.error("model_load_failed", extra={"fields": {"error": state.error}})
            return
        state.status, state.loaded_at = "ready", time.monotonic()
        log.info("model_load_done", extra={"fields": {"load_s": round(time.monotonic() - t0, 2)}})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(settings.log_dir)
        threading.Thread(target=load_model, name="model-load", daemon=True).start()
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="ivrit-service", lifespan=lifespan)
    app.state.model_state = state

    def error_response(request_id: str, err: ApiError) -> JSONResponse:
        headers = {"X-Request-ID": request_id, **(err.headers or {})}
        return JSONResponse(
            {"error": err.code, "detail": err.detail, "request_id": request_id},
            status_code=err.status,
            headers=headers,
        )

    @app.middleware("http")
    async def reject_oversized(request: Request, call_next):
        # Refuse before the body is read when the client declares its size.
        if request.url.path == "/transcribe":
            declared = request.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + MULTIPART_SLACK_BYTES:
                request_id = uuid.uuid4().hex
                log.info("request", extra={"fields": {
                    "request_id": request_id, "file_bytes": int(declared), "status": 413,
                    "result": "file_too_large", "error": "declared content-length over limit",
                }})
                return error_response(request_id, ApiError(
                    413, "file_too_large", f"upload exceeds {settings.max_upload_bytes} bytes"))
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        request_id = uuid.uuid4().hex
        fields = sorted({".".join(str(p) for p in e["loc"][1:]) for e in exc.errors()})
        log.info("request", extra={"fields": {
            "request_id": request_id, "status": 422, "result": "invalid_request",
            "error": f"invalid fields: {', '.join(fields)}",
        }})
        return error_response(request_id, ApiError(422, "invalid_request", f"invalid or missing fields: {', '.join(fields)}"))

    @app.get("/health")
    async def health():
        body = {
            "status": state.status,
            "model_loaded": state.status == "ready",
            "model": settings.model_id,
            "model_revision": settings.model_revision,
            "compute_type": settings.compute_type,
            "vad_filter_default": settings.vad_filter_default,
            "uptime_s": round(time.monotonic() - started, 1),
            "queue_depth": pending,
        }
        if state.error:
            body["error"] = state.error
        return JSONResponse(body, status_code=200 if state.status == "ready" else 503)

    @app.post("/transcribe")
    async def transcribe(
        file: UploadFile = File(...),
        language: str = Form("he"),
        beam_size: int = Form(5),
        vad_filter: bool | None = Form(None),
        hotwords: str | None = Form(None),
        word_timestamps: bool = Form(False),
        channels: str | None = Form(None),
        srt: bool = Form(False),
    ):
        nonlocal pending
        request_id = uuid.uuid4().hex
        t0 = time.monotonic()
        if vad_filter is None:
            vad_filter = settings.vad_filter_default
        fields: dict = {"request_id": request_id, "language": language, "beam_size": beam_size,
                        "vad_filter": vad_filter, "hotwords_chars": len(hotwords or ""),
                        "word_timestamps": word_timestamps, "channels": channels, "srt": srt}
        tmp_path: Path | None = None
        try:
            if state.status != "ready":
                if state.status == "loading":
                    raise ApiError(503, "model_loading", "model is still loading; retry shortly", {"Retry-After": "30"})
                raise ApiError(503, "model_unavailable", "model failed to load; see /health")
            language = language.strip().lower()
            if language not in _LANGUAGE_CODES:
                raise ApiError(422, "invalid_language", f"unsupported language code: {language!r}")
            if not 1 <= beam_size <= BEAM_SIZE_MAX:
                raise ApiError(422, "invalid_beam_size", f"beam_size must be 1..{BEAM_SIZE_MAX}")
            if hotwords is not None and len(hotwords) > HOTWORDS_MAX_CHARS:
                raise ApiError(422, "invalid_hotwords", f"hotwords longer than {HOTWORDS_MAX_CHARS} characters")
            speaker_channels = None
            if channels is not None and channels.strip():
                try:
                    speaker_channels = parse_channels(channels)
                except ValueError as exc:
                    raise ApiError(422, "invalid_channels", str(exc))

            tmp_path, size = await _save_upload(file, settings)
            fields["file_bytes"] = size
            if size == 0:
                raise ApiError(400, "empty_file", "uploaded file is empty")

            if pending >= settings.queue_max + 1:
                raise ApiError(503, "queue_full", "too many requests in queue; retry later", {"Retry-After": "60"})
            pending += 1
            try:
                loop = asyncio.get_running_loop()
                queued_at = time.monotonic()
                result = await loop.run_in_executor(
                    executor, _work, engine, settings, tmp_path,
                    Options(language, beam_size, vad_filter, hotwords or None, word_timestamps, speaker_channels),
                    queued_at,
                )
            finally:
                pending -= 1

            fields.update(duration_s=result["duration_s"], queue_wait_s=result.pop("queue_wait_s"),
                          processing_s=result["processing_s"], segments=len(result["segments"]),
                          status=200, result="ok")
            result.update(model=settings.model_id, model_revision=settings.model_revision)
            if srt:
                result["srt"] = to_srt(result["segments"])
            return JSONResponse(result, headers={"X-Request-ID": request_id})

        except ApiError as err:
            fields.update(status=err.status, result=err.code, error=err.detail)
            return error_response(request_id, err)
        except AudioTooLong as exc:
            fields.update(duration_s=round(exc.duration_s, 3), status=422, result="audio_too_long", error=str(exc))
            return error_response(request_id, ApiError(422, "audio_too_long", str(exc)))
        except InvalidChannels as exc:
            fields.update(status=422, result="invalid_channels", error=str(exc))
            return error_response(request_id, ApiError(422, "invalid_channels", str(exc)))
        except InvalidAudio as exc:
            fields.update(status=415, result="invalid_audio", error=str(exc))
            return error_response(request_id, ApiError(415, "invalid_audio", str(exc)))
        except Exception as exc:
            fields.update(status=500, result="internal_error", error=type(exc).__name__)
            log.exception("transcribe_failed", extra={"fields": {"request_id": request_id}})
            return error_response(request_id, ApiError(500, "internal_error", "transcription failed"))
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            fields["total_s"] = round(time.monotonic() - t0, 3)
            log.info("request", extra={"fields": fields})

    return app


async def _save_upload(file: UploadFile, settings: Settings) -> tuple[Path, int]:
    """Copy the upload to a private temp file, enforcing the byte limit."""
    fd, name = tempfile.mkstemp(prefix="upload-", dir=settings.tmp_dir)
    path = Path(name)
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(COPY_CHUNK):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise ApiError(413, "file_too_large", f"upload exceeds {settings.max_upload_bytes} bytes")
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    return path, size


def _work(engine: Engine, settings: Settings, path: Path, options: Options, queued_at: float) -> dict:
    """Runs on the single worker thread."""
    started = time.monotonic()
    duration = probe_duration(path, settings.max_duration_s)
    if duration > settings.max_duration_s:
        raise AudioTooLong(duration, settings.max_duration_s)
    result = engine.transcribe(path, options)
    result["processing_s"] = round(time.monotonic() - started, 3)
    result["queue_wait_s"] = round(started - queued_at, 3)
    return result

