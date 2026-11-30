from __future__ import annotations

import io
import math
import struct
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

TRANSCRIPT = "שלום עולם זה טקסט סודי"


def make_wav(seconds: float, rate: int = 8000) -> bytes:
    """A mono 16-bit sine tone of the given length."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        w.writeframes(b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(frames)
        ))
    return buf.getvalue()


class FakeEngine:
    """Stands in for WhisperEngine. Load and transcribe can be held open."""

    def __init__(self, load_gate: threading.Event | None = None, load_error: Exception | None = None,
                 work_gate: threading.Event | None = None):
        self.load_gate = load_gate
        self.load_error = load_error
        self.work_gate = work_gate
        self.work_started = threading.Event()
        self.calls = []

    def load(self) -> None:
        if self.load_gate is not None:
            self.load_gate.wait(10)
        if self.load_error is not None:
            raise self.load_error

    def transcribe(self, path: Path, options) -> dict:
        self.calls.append(options)
        self.work_started.set()
        if self.work_gate is not None:
            self.work_gate.wait(10)
        return {"text": TRANSCRIPT, "segments": [{"start": 0.0, "end": 1.0, "text": TRANSCRIPT}], "duration_s": 1.0}


def wait_ready(client: TestClient, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health").status_code == 200:
            return
        time.sleep(0.02)
    raise AssertionError("model never became ready")


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def _make(engine=None, **overrides) -> tuple[TestClient, FakeEngine, Settings]:
        engine = engine or FakeEngine()
        settings = Settings(log_dir=tmp_path / "logs", tmp_dir=tmp_path, **overrides)
        client = TestClient(create_app(settings, engine))
        client.__enter__()
        clients.append(client)
        return client, engine, settings

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    c, engine, settings = make_client()
    wait_ready(c)
    c.engine, c.settings = engine, settings
    return c
