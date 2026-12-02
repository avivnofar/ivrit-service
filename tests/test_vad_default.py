"""VAD_FILTER_DEFAULT: the vad_filter used when a request does not send one."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.config import Settings
from conftest import make_wav, wait_ready

WAV_1S = make_wav(1.0)
REPO = Path(__file__).resolve().parent.parent


def post(client, **fields):
    return client.post("/transcribe", files={"file": ("a.wav", WAV_1S, "audio/wav")}, data=fields)


def last_request_log(settings) -> dict:
    lines = (settings.log_dir / "service.log").read_text(encoding="utf-8").splitlines()
    return [l for l in map(json.loads, lines) if l["event"] == "request"][-1]


# --- parsing the variable ---------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    (None, True),
    ("true", True),
    ("false", False),
    ("TRUE", True),
    (" False ", False),
])
def test_env_values(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("VAD_FILTER_DEFAULT", raising=False)
    else:
        monkeypatch.setenv("VAD_FILTER_DEFAULT", raw)
    assert Settings().vad_filter_default is expected


@pytest.mark.parametrize("raw", ["", "1", "0", "yes", "off", "maybe"])
def test_invalid_env_value_fails_settings(monkeypatch, raw):
    monkeypatch.setenv("VAD_FILTER_DEFAULT", raw)
    with pytest.raises(ValueError, match="VAD_FILTER_DEFAULT"):
        Settings()


def test_invalid_env_value_stops_the_app_factory(tmp_path):
    # The container runs `uvicorn app.main:create_app --factory`; the factory must raise.
    code = "from app.main import create_app; create_app()"
    env = {"VAD_FILTER_DEFAULT": "maybe", "LOG_DIR": str(tmp_path), "PATH": ""}
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    assert "VAD_FILTER_DEFAULT must be true or false" in r.stderr


# --- effect on requests --------------------------------------------------------------

@pytest.mark.parametrize("default", [True, False])
def test_request_without_vad_filter_uses_setting(make_client, default):
    c, engine, settings = make_client(vad_filter_default=default)
    wait_ready(c)
    assert post(c).status_code == 200
    assert engine.calls[-1].vad_filter is default
    assert last_request_log(settings)["vad_filter"] is default


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("sent,expected", [("true", True), ("false", False)])
def test_request_value_overrides_setting(make_client, default, sent, expected):
    c, engine, settings = make_client(vad_filter_default=default)
    wait_ready(c)
    assert post(c, vad_filter=sent).status_code == 200
    assert engine.calls[-1].vad_filter is expected
    assert last_request_log(settings)["vad_filter"] is expected


@pytest.mark.parametrize("default", [True, False])
def test_health_shows_setting(make_client, default):
    c, _, _ = make_client(vad_filter_default=default)
    wait_ready(c)
    assert c.get("/health").json()["vad_filter_default"] is default
