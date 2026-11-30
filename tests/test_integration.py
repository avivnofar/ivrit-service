"""Integration test: the real model on a short public Hebrew clip.

Skipped unless INTEGRATION_MODEL_PATH points at a CTranslate2 Whisper model
directory (the output of model-fetch). Set MODEL_ID to the model's real name if
it is not the pinned turbo model, so results are labelled honestly.
The clip is downloaded once and checked against a SHA-256; see tests/README.md.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

CLIP_URL = "https://upload.wikimedia.org/wikipedia/commons/c/c3/He-crow.ogg"
CLIP_SHA256 = "26d6d52486047296642937dcd67a8b4c5909af1bccd3aff5793dca183bcf055b"
CLIP_DURATION_S = 102.96

MODEL_PATH = os.environ.get("INTEGRATION_MODEL_PATH")
pytestmark = pytest.mark.skipif(not MODEL_PATH, reason="INTEGRATION_MODEL_PATH not set")


@pytest.fixture(scope="module")
def clip() -> bytes:
    cache = Path(os.environ.get("INTEGRATION_CLIP_CACHE", Path(__file__).parent / ".cache")) / "He-crow.ogg"
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(CLIP_URL, headers={"User-Agent": "ivrit-service-tests/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cache.write_bytes(r.read())
    data = cache.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CLIP_SHA256, "clip changed upstream"
    return data


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    settings = Settings(log_dir=tmp_path_factory.mktemp("logs"), model_path_override=Path(MODEL_PATH))
    with TestClient(create_app(settings)) as c:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            h = c.get("/health")
            if h.status_code == 200 or h.json()["status"] == "error":
                break
            time.sleep(0.5)
        assert h.status_code == 200, h.json()
        c.settings = settings
        yield c


def test_hebrew_clip(client, clip):
    r = client.post("/transcribe", files={"file": ("He-crow.ogg", clip, "audio/ogg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["duration_s"] - CLIP_DURATION_S) < 1
    hebrew = len(re.findall(r"[א-ת]", body["text"]))
    assert hebrew > 200, body["text"][:200]
    assert body["segments"] and all(s["end"] >= s["start"] for s in body["segments"])
    if "turbo" in client.settings.model_id:
        assert "עורב" in body["text"]
    print(f"\nINTEGRATION model={client.settings.model_id} audio_s={body['duration_s']} "
          f"processing_s={body['processing_s']} s_per_audio_min={body['processing_s'] / body['duration_s'] * 60:.2f}")


def test_corrupt_ogg_is_4xx_and_service_survives(client, clip):
    broken = clip[:4096] + os.urandom(200_000)  # real Ogg header, garbage body
    r = client.post("/transcribe", files={"file": ("broken.ogg", broken, "audio/ogg")})
    assert 400 <= r.status_code < 500, r.text
    r = client.post("/transcribe", files={"file": ("junk.ogg", os.urandom(50_000), "audio/ogg")})
    assert 400 <= r.status_code < 500, r.text
    assert client.get("/health").status_code == 200
