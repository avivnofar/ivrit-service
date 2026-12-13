# ivrit-service

**Hebrew speech-to-text you can run yourself, on a small CPU-only server.**

This project takes the open Hebrew speech models published by
[ivrit.ai](https://ivrit.ai) and turns them into a service that other tools and
AI agents can call. It follows the model's life cycle in three stages:

1. **Import:** pull the ivrit.ai Whisper model from Hugging Face, pinned to an
   exact revision, and run it through the official
   [`ivrit`](https://github.com/ivrit-ai/ivrit-py) package. **Done.**
2. **Apply:** serve it as a small HTTP API in a container, on an arm64 server
   with no GPU, for transcription jobs from agents and scripts. **Built (v1).**
3. **Evaluate and train:** measure accuracy on real recordings, compare it with
   other engines, and fine-tune the model only where the measurements show a
   gap. **Planned.**

Credit: the models and the `ivrit` package come from the
[ivrit.ai](https://github.com/ivrit-ai) project. This repo adds the service,
the container and the operating setup around them.

---

A small, self-contained Hebrew speech-to-text HTTP service. It runs
[ivrit.ai](https://ivrit.ai)'s `ivrit-ai/whisper-large-v3-turbo-ct2` model on
CPU (int8) with faster-whisper, loaded through the official
[`ivrit`](https://github.com/ivrit-ai/ivrit-py) package (MIT).

It is built to run as its own container next to other containers on one host
(an arm64 Oracle VM), reachable only over an internal Docker network.

- `POST /transcribe` — upload audio, get text plus timed segments.
- `GET /health` — model state, model name and revision, uptime.
- One worker. Requests are processed one at a time; up to `QUEUE_MAX` (8)
  more wait in line, beyond that the service answers 503.
- JSON-lines logs to stdout and `/logs/service.log` (10 MB × 5 rotation).
  Logs carry metadata only, never transcript text or audio.

## Model

| | |
|---|---|
| Model | `ivrit-ai/whisper-large-v3-turbo-ct2` (Apache-2.0) |
| Pinned revision | `72ad623a37947395efcc3933132353790e5a12f5` (HF commit, 2025-10-27) |
| Compute | `compute_type=int8` on CPU (CTranslate2 reports `int8_float32`) |
| Location | named volume `ivrit-models`, mounted at `/models`; **not** in the image |

The revision is set in `app/config.py` (`DEFAULT_MODEL_REVISION`). To move to
a new revision, change it there, rebuild, and re-run `model-fetch`.

Note: the `ivrit` package itself defaults CPU to float32, with a comment that
int8 can reduce accuracy. This service uses int8 by design (RAM budget). Set
`COMPUTE_TYPE=float32` to compare; expect roughly double the RAM.

## Running it

All commands run from the directory that holds `docker-compose.yml`.

### 1. Fetch the model (once)

```sh
docker compose --profile fetch run --rm model-fetch
```

This downloads the pinned revision (~1.6 GB) into the `ivrit-models` volume
and exits. It is the only piece that needs internet access, so it runs on the
default network. Re-running it is safe: a complete download is left alone.

### 2. Start the service

```sh
mkdir -p logs && sudo chown 10001:10001 logs   # the container runs as uid 10001
IVRIT_TAG=<short-sha> docker compose up -d ivrit
docker compose ps        # health: starting → healthy (model load ~10 s on 1.5 cores)
```

`IVRIT_TAG` defaults to `latest`; pinning the short SHA from CI is safer.
If `logs/` is not writable by uid 10001, the service still runs and logs to
stdout only (it logs a `file_logging_disabled` warning).

The image is published to GHCR as a public package, so the host pulls it
without logging in.

### 3. Call it

The service publishes no ports. Call it from a container on `ivrit-internal`
(below), or for a quick check:

```sh
docker compose exec ivrit python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode())"
```

Request:

```sh
curl -s http://ivrit:8000/transcribe \
  -F file=@meeting.ogg \
  -F language=he \
  -F beam_size=5 \
  -F vad_filter=true \
  -F hotwords="ivrit.ai NanoClaw"
```

Only `file` is required. Defaults: `language=he`, `beam_size=5`
(allowed 1–10), `vad_filter` from `VAD_FILTER_DEFAULT` (`true` unless set,
see [Turning VAD off by default](#turning-vad-off-by-default)), no `hotwords`
(max 1000 chars). A `vad_filter` sent with the request always wins.

Response (200):

```json
{
  "text": "עורב – מתוך ויקיפדיה ...",
  "segments": [{"start": 0.0, "end": 4.2, "text": "עורב – מתוך ויקיפדיה ..."}],
  "duration_s": 102.961,
  "processing_s": 188.152,
  "model": "ivrit-ai/whisper-large-v3-turbo-ct2",
  "model_revision": "72ad623a37947395efcc3933132353790e5a12f5"
}
```

#### Word times, speakers by channel, SRT

Three optional fields, all off by default. With none of them sent, the
response is exactly as above.

```sh
curl -s http://ivrit:8000/transcribe \
  -F file=@studio-multitrack.wav \
  -F word_timestamps=true \
  -F channels=2,3,6 \
  -F srt=true
```

- `word_timestamps=true` — each segment gets
  `"words": [{"start", "end", "word", "probability"}]`.
- `channels=2,3,6` — for a multitrack file with one microphone per speaker
  (1-based channel numbers). The service mixes those channels to mono (plain
  sum), runs `dynaudnorm=f=500:g=11:p=0.95:m=100` on the mix (the quiet-speech
  fix from `docs/baseline.md`), and transcribes that. Each word gets
  `"speaker": "ch2"` for the channel that is loudest under it (RMS on the raw
  channels, before the mix), or `"overlap"` when the top two are within 3 dB.
  Each segment gets the majority label of its words. Word times are computed
  for labelling even when `word_timestamps` is false; they are only returned
  when it is true. A channel the file does not have → 422 `invalid_channels`.
- `srt=true` — adds `"srt"`: one cue per segment, the segment's speaker (if
  any) at the start of the line, e.g. `[ch3] ...`.

Every response carries an `X-Request-ID` header; errors carry it in the body
too, so a failure can be matched to its log line.

| Status | `error` | When |
|---|---|---|
| 400 | `empty_file` | zero-byte upload |
| 413 | `file_too_large` | over 100 MB (`MAX_UPLOAD_BYTES`) |
| 415 | `invalid_audio` | not decodable audio (corrupt, truncated, not audio) |
| 422 | `audio_too_long` | over 2 hours (`MAX_DURATION_S`) |
| 422 | `invalid_request`, `invalid_language`, `invalid_beam_size`, `invalid_hotwords`, `invalid_channels` | bad fields |
| 503 | `model_loading` | model still loading (`Retry-After: 30`) |
| 503 | `model_unavailable` | model failed to load — see `/health` |
| 503 | `queue_full` | more than `QUEUE_MAX` requests waiting (`Retry-After: 60`) |
| 500 | `internal_error` | anything else; the worker keeps running |

Duration is checked before transcription by reading container metadata
(or summing packet durations, without decoding). Speed is roughly 1.6–1.9×
slower than real time on the measured CPU (see below), so a 2-hour file takes
over 3 hours and blocks the queue for that long. Callers should set long
client timeouts.

`GET /health` returns 200 when ready, 503 while loading or after a failed load:

```json
{"status": "ready", "model_loaded": true, "model": "ivrit-ai/whisper-large-v3-turbo-ct2",
 "model_revision": "72ad623a37947395efcc3933132353790e5a12f5", "compute_type": "int8",
 "vad_filter_default": true, "uptime_s": 195.6, "queue_depth": 0}
```

### 4. Read the logs

```sh
docker compose logs -f ivrit          # stdout
tail -f logs/service.log              # same lines, on the host
jq 'select(.event=="request")' logs/service.log
```

One `request` line per transcription request:

```json
{"ts": "...", "level": "info", "logger": "ivrit_service", "event": "request",
 "request_id": "6fef86af...", "language": "he", "beam_size": 5, "vad_filter": true,
 "hotwords_chars": 0, "file_bytes": 1363042, "duration_s": 102.961,
 "queue_wait_s": 0.0, "processing_s": 188.152, "segments": 41,
 "status": 200, "result": "ok", "total_s": 188.4}
```

`vad_filter` is the value actually used: the request's own, or
`VAD_FILTER_DEFAULT` when the request did not send one.

Failed requests have `status`, `result` (the error code) and `error` (a short
reason). Hotwords are logged as a length only.

## Calling it from another container

`ivrit-internal` is created by this compose project with a fixed name. Another
compose project on the same host joins it as an external network:

```yaml
services:
  my-app:
    networks: [default, ivrit-internal]

networks:
  ivrit-internal:
    external: true
```

or, for a plain container: `docker network connect ivrit-internal <container>`.
Then call `http://ivrit:8000/transcribe`. Start this project first so the
network exists.

To read the service's logs from another container, mount the log directory
read-only, e.g. `- /path/to/ivrit-service/logs:/ivrit-logs:ro`.

## Manual verification at deploy time

**Egress block — NOT TESTED.** `ivrit-internal` is declared `internal: true`,
which should stop the `ivrit` container from reaching the internet. This was
not tested: the build sandbox has no Docker. Check it on the VM after the first
start:

```sh
# expected: fails (network unreachable / timeout)
docker compose exec ivrit python -c "import urllib.request;urllib.request.urlopen('https://huggingface.co', timeout=5)"
# expected: succeeds — model-fetch is on the default network
docker compose --profile fetch run --rm model-fetch
```

Also worth checking on the VM: `docker inspect --format '{{.State.Health.Status}}' ivrit-ivrit-1`
reaches `healthy`, and `docker stats` shows memory under the 3 GB limit
during a long transcription.

## Measured numbers

Sandbox: **Ampere Neoverse-N1** (aarch64, `lscpu`), 2 cores visible, cgroup
limit 1.5 CPU and 4 GiB, Python 3.14.10, turbo model at the pinned revision,
int8. Not measured inside Docker; numbers on the VM will differ with its core
count.

| What | Value |
|---|---|
| Model load time | 8–9 s (from a warm page cache) |
| Service RSS after load | 1,106 MiB (peak during load 1,688 MiB) |
| Service RSS after a 103 s clip | 1,534 MiB (peak 1,892 MiB) |
| Benchmark script peak RSS (2 runs) | 2,611 MB |
| Processing time per audio minute | 95–111 s (103 s Hebrew clip, beam 5, VAD on) |

Re-measure on any machine with:

```sh
python -m scripts.benchmark /models/ivrit-ai--whisper-large-v3-turbo-ct2/<sha> clip.ogg
```

## Configuration

Environment variables (all optional):

| Variable | Default | |
|---|---|---|
| `MODEL_ID` / `MODEL_REVISION` | pinned values above | change together |
| `MODELS_DIR` | `/models` | model is read from `<dir>/<org>--<name>/<sha>` |
| `MODEL_PATH` | — | explicit model directory, overrides the layout |
| `COMPUTE_TYPE` | `int8` | |
| `CPU_THREADS` | `0` (all visible cores) | |
| `MAX_UPLOAD_BYTES` | `104857600` | 100 MB |
| `MAX_DURATION_S` | `7200` | 2 h |
| `QUEUE_MAX` | `8` | waiting requests beyond the one in progress |
| `VAD_FILTER_DEFAULT` | `true` | `vad_filter` for requests that don't send one; `true` or `false` (any case), anything else stops startup |
| `LOG_DIR` | `/logs` | |

### Turning VAD off by default

Leave `docker-compose.yml` as it is. Next to it, create
`docker-compose.override.yml` (Compose merges it automatically) — the one line
that matters is `VAD_FILTER_DEFAULT`:

```yaml
services:
  ivrit:
    environment:
      VAD_FILTER_DEFAULT: "false"
```

Then `docker compose up -d ivrit` and check `/health` shows
`"vad_filter_default": false`. Callers that send `vad_filter` keep getting what
they ask for. Quote the value: a typo such as `"no"` makes the service exit at
startup instead of silently using a default. With `restart: unless-stopped`
it then restarts in a loop and `/health` never answers; the reason is in
`docker compose logs ivrit`.

## Evaluation (WER / CER)

`eval/run_eval.py` sends recordings with known transcripts to the running
service and scores what comes back. It is a separate tool: its dependencies are
in `eval/requirements.txt` and never go into the service image.

**Audio stays outside this repo.** No recordings, no manifests that point at
private recordings, no transcripts of real people. Keep them on the VM (or
wherever you run the tool) and pass the path.

Manifest: a UTF-8 CSV with a header row and two columns. Relative paths are
resolved against the manifest's own directory. A BOM (as spreadsheets write it)
is fine; quote any text that contains a comma.

```csv
audio_path,reference_text
clips/001.ogg,"שלום, זו הקלטה ראשונה"
/data/eval/002.wav,ההקלטה השנייה
```

Run it from any container on `ivrit-internal` (the service publishes no
ports):

```sh
uv venv -p 3.11 && uv pip install -r eval/requirements.txt
python eval/run_eval.py /data/eval/manifest.csv --url http://ivrit:8000 --out /data/eval/results.csv
```

It sends one file at a time with `language=he` (`--language` to change),
waits up to 4 hours per file (`--timeout`), and retries a file up to 3 times
when the service answers 503 `model_loading` or `queue_full`, waiting for
`Retry-After`. It ignores `HTTP(S)_PROXY` unless you pass `--use-env-proxy`,
because a proxy outside the Docker network cannot reach `ivrit`.

Each file's row is written to the results CSV and flushed as soon as it is
scored, so a run that is killed part-way keeps what it finished. It refuses to
overwrite an existing results file; continue it with `--resume`, which skips
files that already have an `ok` row, retries the ones that failed, and prints
totals over every row in the file. `--max-files N` stops after N new files, so
a long manifest can be worked through in chunks:

```sh
python eval/run_eval.py manifest.csv --url http://ivrit:8000 --out results.csv --resume --max-files 40
```

To compare decoding settings, `--vad-filter true|false` and `--beam-size N`
are sent as the service's form fields of the same name. Without them nothing
is sent and the service's defaults apply. The setting is not stored in the
CSV, so give each setting its own `--out`.

Output: one line per file while it runs, then the totals, and a results CSV
with per-file WER, CER, error counts, `audio_s`, `processing_s`, the
normalized reference and hypothesis, and the raw hypothesis. Exit code is 1 if
any file failed. Example of the totals:

```text
files: 40  ok: 39  failed: 1
WER: 12.34%  (321 errors / 2601 reference words)
CER: 4.56%  (612 errors / 13420 reference chars)
audio: 2410.5 s  processing: 4380.2 s
processing / audio: 1.82x
```

(The numbers above show the format only; nothing has been measured with this
tool yet.)

How it scores:

- Both texts go through `eval/normalize.py` first: niqqud and cantillation
  removed, geresh/gershayim/quotes deleted inside the word (`צה"ל` → `צהל`),
  every other punctuation mark or symbol (including maqaf, `-`, `%`, `₪`)
  becomes a space, bidi marks removed, Latin lowercased, whitespace collapsed.
  Digits and number words are not unified (`3` ≠ `שלוש`). This follows
  ivrit-ai's own `evaluate_model.py`, except that words inside `(...)` and
  `[...]` are kept rather than dropped.
- WER is word-level Levenshtein distance over reference words; CER is the same
  over characters, spaces included.
- The totals are corpus-level (all errors / all reference words), so a long
  file counts more than a short one. Failed files are listed and left out.
- `audio_s` is the `duration_s` the service returns.

Tests use text fixtures and a mocked HTTP endpoint only:

```sh
pytest eval/tests
```

## Development

Python 3.14 (the newest release with aarch64 wheels for every dependency; see
`docs/context/decisions.md`).

```sh
uv venv -p 3.14 && uv pip sync requirements.txt && uv pip install -r requirements-dev.txt
pytest                                   # unit tests, fake model
INTEGRATION_MODEL_PATH=/path/to/model pytest tests/test_integration.py -s
```

`requirements.txt` is generated with hashes from `requirements.in`; the
command is in that file's header. CI (`.github/workflows/build.yml`) builds
linux/arm64 under QEMU and pushes `:<short-sha>` and `:latest` to GHCR, only on
push to `main` or manual dispatch.

## Credits

- [ivrit-ai/ivrit-py](https://github.com/ivrit-ai/ivrit-py) (MIT) — model loading.
- [ivrit-ai/runpod-serverless](https://github.com/ivrit-ai/runpod-serverless)
  (MIT, © 2024 ivrit.ai) — read as a reference only, no code copied. Ideas
  taken: install `ffmpeg` from apt in the image, and load the model with
  `local_files_only=True` from a pre-fetched copy. Not taken: their GPU/PyTorch
  base image and baking models into the image.
- Model: [ivrit-ai/whisper-large-v3-turbo-ct2](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2) (Apache-2.0).
