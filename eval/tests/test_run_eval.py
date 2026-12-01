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


def _names_sent(log):
    def handler(request):
        body = request.read().decode("utf-8", "replace")
        log.append(body.split('filename="', 1)[1].split('"', 1)[0])
        return fake_service(request)
    return handler


def test_each_row_is_on_disk_before_the_next_request(manifest, tmp_path):
    out = tmp_path / "results.csv"
    seen = []

    def handler(request):
        # By the time file N+1 is sent, the CSV must already hold rows 1..N.
        seen.append([r["audio_path"].rsplit("/", 1)[-1] for r in csv.DictReader(out.open(encoding="utf-8"))])
        return fake_service(request)

    run_eval.main([str(manifest), "--url", "http://svc:8000", "--out", str(out)],
                  transport=httpx.MockTransport(handler))
    assert seen == [[], ["a.ogg"], ["a.ogg", "b.ogg"]]


def test_crash_mid_run_keeps_finished_rows(manifest, tmp_path):
    out = tmp_path / "results.csv"

    def handler(request):
        if b'filename="b.ogg"' in request.read():
            raise KeyboardInterrupt  # stands in for the process being killed
        return fake_service(request)

    with pytest.raises(KeyboardInterrupt):
        run_eval.main([str(manifest), "--url", "http://svc:8000", "--out", str(out)],
                      transport=httpx.MockTransport(handler))
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [(r["audio_path"].rsplit("/", 1)[-1], r["status"]) for r in rows] == [("a.ogg", "ok")]


def test_resume_skips_scored_files_retries_failed_and_summarizes_all(manifest, tmp_path, capsys):
    out = tmp_path / "results.csv"
    first = []
    run_eval.main([str(manifest), "--url", "http://svc:8000", "--out", str(out), "--max-files", "2"],
                  transport=httpx.MockTransport(_names_sent(first)))
    assert first == ["a.ogg", "b.ogg"]
    # Make b.ogg look like it failed last time; it must be sent again.
    rows = run_eval.read_results(out)
    rows[1].status, rows[1].error = "error", "ConnectError: refused"
    run_eval.write_results(rows, out)
    capsys.readouterr()

    second = []
    code = run_eval.main([str(manifest), "--url", "http://svc:8000", "--out", str(out), "--resume"],
                         transport=httpx.MockTransport(_names_sent(second)))
    printed = capsys.readouterr().out
    assert second == ["b.ogg", "broken.ogg"]  # a.ogg skipped; missing.ogg fails before any request
    assert code == 1
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    names = [r["audio_path"].rsplit("/", 1)[-1] for r in rows]
    assert names == ["a.ogg", "b.ogg", "broken.ogg", "missing.ogg"]  # old error row replaced, no duplicates
    assert "resume: 1 file(s) already scored, 3 to go" in printed
    # Same summary as one uninterrupted run over the whole manifest.
    assert "files: 4  ok: 2  failed: 2" in printed
    assert "WER: 16.67%" in printed


def test_resume_when_everything_is_done_sends_nothing(manifest, tmp_path, capsys):
    out = tmp_path / "results.csv"
    run_eval.main([str(manifest), "--url", "http://svc:8000", "--out", str(out), "--max-files", "2"],
                  transport=httpx.MockTransport(fake_service))
    m2 = tmp_path / "two.csv"
    m2.write_text("\n".join(manifest.read_text(encoding="utf-8-sig").splitlines()[:3]) + "\n", encoding="utf-8")
    sent = []
    code = run_eval.main([str(m2), "--url", "http://svc:8000", "--out", str(out), "--resume"],
                         transport=httpx.MockTransport(_names_sent(sent)))
    assert sent == [] and code == 0
    assert "files: 2  ok: 2  failed: 0" in capsys.readouterr().out


def test_existing_results_need_resume(manifest, tmp_path):
    out = tmp_path / "results.csv"
    out.write_text("keep me\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="--resume"):
        run_eval.main([str(manifest), "--url", "http://svc:8000", "--out", str(out)],
                      transport=httpx.MockTransport(fake_service))
    assert out.read_text(encoding="utf-8") == "keep me\n"


def _form_fields(body: str) -> dict:
    """Plain (non-file) multipart fields of a request body, as {name: value}."""
    fields = {}
    for part in body.split("Content-Disposition: form-data; ")[1:]:
        head, _, rest = part.partition("\r\n\r\n")
        if "filename=" in head:
            continue
        fields[head.split('name="', 1)[1].split('"', 1)[0]] = rest.split("\r\n", 1)[0]
    return fields


def _fields_sent(log):
    def handler(request):
        body = request.read().decode("utf-8", "replace")
        log.append(_form_fields(body))
        return fake_service(request)
    return handler


def test_decode_options_not_sent_by_default(manifest, tmp_path):
    sent = []
    run_eval.main([str(manifest), "--url", "http://svc", "--out", str(tmp_path / "r.csv")],
                  transport=httpx.MockTransport(_fields_sent(sent)))
    assert sent and all(f == {"language": "he"} for f in sent)


@pytest.mark.parametrize("args, expected", [
    (["--vad-filter", "false"], {"language": "he", "vad_filter": "false"}),
    (["--vad-filter", "true", "--beam-size", "1"],
     {"language": "he", "vad_filter": "true", "beam_size": "1"}),
    (["--beam-size", "8"], {"language": "he", "beam_size": "8"}),
])
def test_decode_options_sent_as_form_fields(manifest, tmp_path, capsys, args, expected):
    sent = []
    run_eval.main([str(manifest), "--url", "http://svc", "--out", str(tmp_path / "r.csv"), *args],
                  transport=httpx.MockTransport(_fields_sent(sent)))
    assert len(sent) == 3  # a, b, broken (missing.ogg never sent)
    assert all(f == expected for f in sent)
    assert "form fields: " in capsys.readouterr().out


def test_decode_options_kept_on_resume_and_retry(manifest, tmp_path):
    out = tmp_path / "r.csv"
    run_eval.main([str(manifest), "--url", "http://svc", "--out", str(out), "--max-files", "1",
                   "--vad-filter", "false"], transport=httpx.MockTransport(fake_service))
    sent, calls = [], {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:  # first try of the resumed run: model still loading
            request.read()
            return httpx.Response(503, json={"error": "model_loading"}, headers={"Retry-After": "0"})
        return _fields_sent(sent)(request)

    run_eval.main([str(manifest), "--url", "http://svc", "--out", str(out), "--resume",
                   "--vad-filter", "false", "--beam-size", "2"], transport=httpx.MockTransport(handler))
    assert sent and all(f == {"language": "he", "vad_filter": "false", "beam_size": "2"} for f in sent)


@pytest.mark.parametrize("bad", [["--vad-filter", "no"], ["--beam-size", "0"], ["--beam-size", "x"]])
def test_decode_options_rejected(manifest, tmp_path, bad):
    with pytest.raises(SystemExit) as exc:
        run_eval.main([str(manifest), "--out", str(tmp_path / "r.csv"), *bad])
    assert exc.value.code == 2
    assert not (tmp_path / "r.csv").exists()


def test_real_http_round_trip_sends_decode_options(tmp_path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Handler.seen.clear()
    try:
        (tmp_path / "clip.ogg").write_bytes(b"placeholder")
        m = tmp_path / "m.csv"
        m.write_text("audio_path,reference_text\nclip.ogg,שלום עולם\n", encoding="utf-8")
        code = run_eval.main([str(m), "--url", f"http://127.0.0.1:{srv.server_port}",
                              "--out", str(tmp_path / "r.csv"), "--vad-filter", "false",
                              "--beam-size", "5"])
    finally:
        srv.shutdown()
    assert code == 0
    body = _Handler.seen[0][2]
    assert b'name="vad_filter"\r\n\r\nfalse\r\n' in body
    assert b'name="beam_size"\r\n\r\n5\r\n' in body
