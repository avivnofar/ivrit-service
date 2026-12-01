"""run_eval against a mocked service. No real audio: the "recordings" are a few
placeholder bytes written to pytest's tmp dir at test time, never to the repo."""

import csv
import http.server
import json
import threading

import httpx
import pytest

import run_eval

TRANSCRIPTS = {"a.ogg": "שלום עולם", "b.ogg": "הילד הלך לבית הסופר"}


def fake_service(request: httpx.Request) -> httpx.Response:
    assert request.method == "POST" and request.url.path == "/transcribe"
    body = request.read().decode("utf-8", "replace")
    assert 'name="language"' in body and "\r\n\r\nhe\r\n" in body
    name = body.split('filename="', 1)[1].split('"', 1)[0]
    if name == "broken.ogg":
        return httpx.Response(415, json={"error": "invalid_audio", "detail": "x", "request_id": "r"})
    return httpx.Response(200, json={"text": TRANSCRIPTS[name], "segments": [],
                                      "duration_s": 10.0, "processing_s": 15.5})


@pytest.fixture
def manifest(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for n in ("a.ogg", "b.ogg", "broken.ogg"):
        (audio_dir / n).write_bytes(b"placeholder, not audio")
    m = tmp_path / "manifest.csv"
    # BOM + Hebrew, as a spreadsheet would save it; relative paths
    m.write_text("audio_path,reference_text\n"
                 'audio/a.ogg,"שָׁלוֹם, עוֹלָם"\n'
                 "audio/b.ogg,הילד הלך לבית הספר\n"
                 "audio/broken.ogg,לא משנה\n"
                 "audio/missing.ogg,לא קיים\n", encoding="utf-8-sig")
    return m


def test_end_to_end_with_mock_transport(manifest, tmp_path, capsys):
    out = tmp_path / "results.csv"
    code = run_eval.main([str(manifest), "--url", "http://svc:8000/", "--out", str(out)],
                         transport=httpx.MockTransport(fake_service))
    printed = capsys.readouterr().out
    assert code == 1  # two files failed
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["status"] for r in rows] == ["ok", "ok", "error", "error"]
    assert rows[0]["wer"] == "0.0" and rows[1]["wer"] == "0.25"
    assert rows[2]["http_status"] == "415" and "invalid_audio" in rows[2]["error"]
    assert "FileNotFoundError" in rows[3]["error"]
    assert rows[1]["hypothesis"] == "הילד הלך לבית הסופר"
    # 1 error / 6 reference words; audio and processing summed over ok files
    assert "WER: 16.67%" in printed
    assert "audio: 20.0 s  processing: 31.0 s" in printed
    assert "files: 4  ok: 2  failed: 2" in printed


def test_retries_on_model_loading(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x")
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": "model_loading"}, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"text": "שלום עולם", "processing_s": 1.0, "duration_s": 2.0})

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        rows = run_eval.evaluate([(tmp_path / "a.ogg", "שלום עולם")], c, "http://x", "he",
                                 retries=3, sleep=sleeps.append, log=lambda *_: None)
    assert rows[0].status == "ok" and sleeps == [7.0, 7.0]


def test_gives_up_after_retries(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x")
    handler = lambda r: httpx.Response(503, json={"error": "queue_full"}, headers={"Retry-After": "1"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        rows = run_eval.evaluate([(tmp_path / "a.ogg", "x")], c, "http://x", "he",
                                 retries=2, sleep=lambda s: None, log=lambda *_: None)
    assert rows[0].status == "error" and rows[0].http_status == 503


def test_manifest_missing_column(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("path,text\na.ogg,x\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="audio_path"):
        run_eval.read_manifest(m)


class _Handler(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).seen.append((self.path, self.headers["Content-Type"], body))
        payload = json.dumps({"text": "שלום עולם", "processing_s": 0.5, "duration_s": 1.0}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_real_http_round_trip(tmp_path):
    """Same path over a real socket, to a local stand-in server (not the service)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (tmp_path / "clip.ogg").write_bytes(b"placeholder")
        m = tmp_path / "m.csv"
        m.write_text("audio_path,reference_text\nclip.ogg,שלום עולם\n", encoding="utf-8")
        code = run_eval.main([str(m), "--url", f"http://127.0.0.1:{srv.server_port}",
                              "--out", str(tmp_path / "r.csv"), "--language", "he"])
    finally:
        srv.shutdown()
    assert code == 0
    path, ctype, body = _Handler.seen[0]
    assert path == "/transcribe" and ctype.startswith("multipart/form-data")
    assert b'name="file"; filename="clip.ogg"' in body and b"placeholder" in body
    assert b'name="language"\r\n\r\nhe\r\n' in body
