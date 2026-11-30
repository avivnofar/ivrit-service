"""Unit tests: request validation, limits, model-load states, queue, logging.

The model is replaced by FakeEngine; audio probing (PyAV) is real.
"""

from __future__ import annotations

import json
import threading

import pytest

from conftest import TRANSCRIPT, FakeEngine, make_wav, wait_ready

WAV_1S = make_wav(1.0)


def post(client, data=b"", name="a.wav", **fields):
    return client.post("/transcribe", files={"file": (name, data, "audio/wav")}, data=fields)


# --- happy path -------------------------------------------------------------

def test_transcribe_returns_documented_fields(client):
    r = post(client, WAV_1S)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"text", "segments", "duration_s", "processing_s", "model", "model_revision"}
    assert body["segments"] == [{"start": 0.0, "end": 1.0, "text": TRANSCRIPT}]
    assert body["model"] == "ivrit-ai/whisper-large-v3-turbo-ct2"
    assert body["model_revision"] == client.settings.model_revision
    assert r.headers["X-Request-ID"]


def test_defaults_are_he_beam5_vad_on_no_hotwords(client):
    post(client, WAV_1S)
    opts = client.engine.calls[-1]
    assert (opts.language, opts.beam_size, opts.vad_filter, opts.hotwords) == ("he", 5, True, None)


def test_options_are_passed_through(client):
    r = post(client, WAV_1S, language="EN", beam_size="2", vad_filter="false", hotwords="ivrit, NanoClaw")
    assert r.status_code == 200, r.text
    opts = client.engine.calls[-1]
    assert (opts.language, opts.beam_size, opts.vad_filter, opts.hotwords) == ("en", 2, False, "ivrit, NanoClaw")


# --- validation ---------------------------------------------------------------

@pytest.mark.parametrize("fields,code", [
    ({"language": "xx"}, "invalid_language"),
    ({"language": "hebrew"}, "invalid_language"),
    ({"beam_size": "0"}, "invalid_beam_size"),
    ({"beam_size": "11"}, "invalid_beam_size"),
    ({"beam_size": "abc"}, "invalid_request"),
    ({"vad_filter": "maybe"}, "invalid_request"),
    ({"hotwords": "x" * 1001}, "invalid_hotwords"),
])
def test_invalid_fields_are_422(client, fields, code):
    r = post(client, WAV_1S, **fields)
    assert r.status_code == 422
    assert r.json()["error"] == code
    assert client.engine.calls == []


def test_missing_file_is_422(client):
    r = client.post("/transcribe", data={"language": "he"})
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_request"


def test_empty_file_is_400(client):
    r = post(client, b"")
    assert r.status_code == 400
    assert r.json()["error"] == "empty_file"


# --- limits ------------------------------------------------------------------

def test_declared_oversize_rejected_before_reading_body(make_client):
    c, engine, _ = make_client(max_upload_bytes=1000)
    wait_ready(c)
    r = post(c, b"\0" * 200_000)  # over limit + multipart slack
    assert r.status_code == 413
    assert r.json()["error"] == "file_too_large"
    assert engine.calls == []


def test_oversize_within_multipart_slack_rejected_while_copying(make_client):
    c, engine, _ = make_client(max_upload_bytes=1000)
    wait_ready(c)
    r = post(c, b"\0" * 5000)
    assert r.status_code == 413
    assert r.json()["error"] == "file_too_large"
    assert engine.calls == []


def test_file_at_limit_is_accepted(make_client):
    wav = make_wav(0.5)
    c, _, _ = make_client(max_upload_bytes=len(wav))
    wait_ready(c)
    assert post(c, wav).status_code == 200


def test_audio_over_duration_limit_is_422(make_client):
    c, engine, _ = make_client(max_duration_s=2)
    wait_ready(c)
    r = post(c, make_wav(3.0))
    assert r.status_code == 422
    assert r.json()["error"] == "audio_too_long"
    assert engine.calls == []


def test_audio_at_duration_limit_is_accepted(make_client):
    c, _, _ = make_client(max_duration_s=2)
    wait_ready(c)
    assert post(c, make_wav(2.0)).status_code == 200


# --- corrupt audio -------------------------------------------------------------

@pytest.mark.parametrize("payload", [
    b"this is not audio at all" * 100,
    b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\xff" * 400,  # broken WAV header
    make_wav(1.0)[:30],  # truncated header
])
def test_corrupt_audio_is_415_and_worker_survives(client, payload):
    r = post(client, payload, name="broken.wav")
    assert r.status_code == 415, r.text
    assert r.json()["error"] == "invalid_audio"
    assert post(client, WAV_1S).status_code == 200


# --- model loading -----------------------------------------------------------

def test_request_during_model_load_is_503_then_works(make_client):
    gate = threading.Event()
    c, engine, _ = make_client(FakeEngine(load_gate=gate))
    h = c.get("/health")
    assert h.status_code == 503
    assert h.json()["model_loaded"] is False and h.json()["status"] == "loading"
    r = post(c, WAV_1S)
    assert r.status_code == 503
    assert r.json()["error"] == "model_loading"
    assert r.headers["Retry-After"]
    assert engine.calls == []
    gate.set()
    wait_ready(c)
    assert post(c, WAV_1S).status_code == 200


def test_model_load_failure_is_reported_not_crashed(make_client):
    c, _, _ = make_client(FakeEngine(load_error=FileNotFoundError("no model")))
    for _ in range(100):
        h = c.get("/health")
        if h.json()["status"] == "error":
            break
    assert h.status_code == 503
    assert h.json()["model_loaded"] is False
    assert "no model" in h.json()["error"]
    r = post(c, WAV_1S)
    assert r.status_code == 503
    assert r.json()["error"] == "model_unavailable"


def test_health_fields(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["model"] == "ivrit-ai/whisper-large-v3-turbo-ct2"
    assert len(body["model_revision"]) == 40
    assert body["uptime_s"] >= 0


# --- queue --------------------------------------------------------------------

def test_queue_full_is_503(make_client):
    gate = threading.Event()
    engine = FakeEngine(work_gate=gate)
    c, _, _ = make_client(engine, queue_max=0)
    wait_ready(c)
    first = {}
    t = threading.Thread(target=lambda: first.update(r=post(c, WAV_1S)))
    t.start()
    assert engine.work_started.wait(5)
    r = post(c, WAV_1S)
    assert r.status_code == 503
    assert r.json()["error"] == "queue_full"
    gate.set()
    t.join(5)
    assert first["r"].status_code == 200


# --- logging --------------------------------------------------------------------

def test_request_log_has_metadata_and_no_transcript(client):
    post(client, WAV_1S, hotwords="מילה")
    post(client, b"garbage" * 50)
    log_file = client.settings.log_dir / "service.log"
    text = log_file.read_text(encoding="utf-8")
    assert TRANSCRIPT not in text and "שלום" not in text
    assert "מילה" not in text
    lines = [json.loads(l) for l in text.splitlines()]
    reqs = [l for l in lines if l["event"] == "request"]
    ok, bad = reqs[-2], reqs[-1]
    for key in ("request_id", "file_bytes", "duration_s", "processing_s", "status", "result"):
        assert key in ok, key
    assert ok["status"] == 200 and ok["result"] == "ok" and ok["file_bytes"] == len(WAV_1S)
    assert bad["status"] == 415 and bad["result"] == "invalid_audio" and bad["error"]
