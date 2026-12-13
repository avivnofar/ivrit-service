# ivrit-service — v1 decisions

Brief: Aviv, 2026-11-28 (amended 2026-11-30). Built by Nano Agent on branch
`nano/v1`. This file records why things are the way they are, so a later
session (here or on Aviv's machine) does not have to rediscover it.

## Python 3.14.10

Rule from the brief: newest stable Python with linux/aarch64 wheels for every
pinned dependency, stepping down only on a real install failure.

- **3.15.2 — rejected.** `uv pip compile --python-version 3.15 --python-platform aarch64-manylinux_2_28`:
  > Because onnxruntime>=1.14.0 has no wheels with a matching Python ABI tag
  > (e.g., `cp315`) and faster-whisper>=1.2.1 depends on onnxruntime>=1.14, we
  > can conclude that faster-whisper>=1.2.1 cannot be used.

  onnxruntime 1.32.0 ships cp311–cp314t wheels only. (onnxruntime is used by
  faster-whisper's Silero VAD.)
- **3.14.10 — chosen.** Every dependency installs from aarch64 wheels. The
  Dockerfile base is `python:3.14.10-slim-trixie`, pinned by digest.

Re-check 3.15 when onnxruntime publishes cp315 wheels.

## `ivrit` package vs faster-whisper

The brief asked for `ivrit[faster-whisper]`. ivrit 0.2.7 has **no
`faster-whisper` extra** (only `all`, which pulls torch, pyannote and
speechbrain — far too heavy). So `ivrit==0.2.7` and `faster-whisper==1.2.1`
are pinned separately in `requirements.in`.

- **Loading uses ivrit:** `ivrit.load_model(engine="faster-whisper", model=<local path>, device="cpu", compute_type="int8", cpu_threads=…, local_files_only=True)`.
  Extra kwargs pass through to `WhisperModel`, so int8, the local path and
  offline loading all work through the package.
- **Transcription uses faster-whisper directly** (`wrapper.model_object.transcribe`).
  ivrit 0.2.7's `FasterWhisperModel.transcribe_core` forwards only `language`
  and `word_timestamps`, so `beam_size`, `vad_filter` and `hotwords` would be
  silently dropped.
- **Pinned revision** is handled by `app/fetch_model.py` (`huggingface_hub.snapshot_download(revision=<sha>)`)
  into `/models/<org>--<name>/<sha>`, with a `.revision` marker checked at load.
  ivrit's loader takes a model name or path, not a revision.

ivrit-py declares MIT in `pyproject.toml`; the repo has no LICENSE file.

## Pins worth knowing

- **av==18.1.1, not 19.x.** faster-whisper 1.2.1's `decode_audio` calls
  `av.open(..., metadata_errors="ignore")`; av 19.0.2 removed that argument and
  every transcription fails with `TypeError`. 18.1.1, 17.1.0 and 16.1.0 accept
  it. Lift the pin when faster-whisper drops the argument.
- `requirements.txt` is a hashed lock (`--require-hashes`), so
  `requirements-dev.txt` cannot `-r` it; install both.
- Model: `ivrit-ai/whisper-large-v3-turbo-ct2@72ad623a37947395efcc3933132353790e5a12f5`.

## API choices

- 413 `file_too_large` (>100 MB), checked from Content-Length before reading
  the body and again while streaming to disk.
- 422 `audio_too_long` (>2 h), from container metadata before transcription,
  and rechecked against faster-whisper's decoded duration.
- 415 `invalid_audio` for anything PyAV/faster-whisper cannot decode. The worker
  thread survives (tested).
- 503 `model_loading` (+Retry-After) while the model loads in a background
  thread; 503 `model_unavailable` if loading failed; the process does not exit,
  `/health` reports the error.
- One transcription at a time (single-thread executor); `QUEUE_MAX` waiting
  requests, then 503 `queue_full`.

## Not verified in the build sandbox (no Docker there)

- `internal: true` blocking egress — manual step in README, "NOT TESTED".
- The image build, the HEALTHCHECK, the 3 GB `mem_limit` in practice.
- The CI workflow (runs only on push to main / dispatch).

## Open points

- Speed on the sandbox (Neoverse-N1, 1.5 CPU) is ~95–111 s per audio minute —
  slower than real time. Re-measure on the VM.
- CI builds arm64 under QEMU on ubuntu-latest (slow). GitHub's native arm
  runners (`ubuntu-24.04-arm`) would be much faster; not used because the brief
  specified QEMU.
- The cgroup memory limit counts page cache too; the 1.6 GB model file read at
  load adds to it transiently.
- The GHCR package of a private repo is private: the VM needs `docker login ghcr.io`.

## T9 — word times, speaker by channel, SRT (2026-12-13)

Brief: Aviv, 2026-12-13 (T9 v2, code-only go). Branch `nano/t9-words-speakers`.

- **Fields, all off by default:** `word_timestamps` (bool), `channels`
  (comma list, 1-based, e.g. `2,3,6`), `srt` (bool). With none sent, the
  response is byte-for-byte the shape it was before (existing test unchanged).
- **One field drives both preprocessing and speakers.** The brief names the
  speaker channels once; `channels` turns on the mix + dynaudnorm *and* the
  labels. There is no way to get labels without the preprocessing, or the
  reverse. Split them later if a use appears.
- **Mix = plain sum** of the named channels, not an average — the same as the
  `pan=mono|c0=c1+c2+c5` used in T5/T5v3. The sum may exceed full scale; it
  stays float until dynaudnorm (p=0.95) brings it back under 1.0.
- **dynaudnorm `f=500:g=11:p=0.95:m=100`** (T8's tuned values, not T5's
  `f=150:g=15`). Applied only when `channels` is sent; plain uploads are not
  touched.
- **No ffmpeg CLI, no new dependency.** Decode, resample (16 kHz, planar
  float, original layout so channel N stays channel N) and dynaudnorm all go
  through PyAV's bundled FFmpeg (`av.filter.Graph`). numpy was already in the
  lock (via faster-whisper). Streaming: decoded audio is mixed and pushed into
  the filter in 10 s chunks, so only the mono result is held in memory, not the
  raw channels.
- **Energy for labels** is kept per 10 ms frame (mean square) per named
  channel, from the raw channels after resampling to 16 kHz but before the mix
  and before dynaudnorm. For a 2 h, 3-channel file that is ~2 MB.
- **Word label:** mean energy over the frames the word covers (at least one
  frame; times clamped to the file). Loudest channel wins; if the top two are
  within 3 dB (strictly less than 3.0) the word is `overlap`. One named
  channel → always that channel.
- **Segment label:** majority of its words' labels, `overlap` counts as a
  label; ties go to the label that appears first in the segment. A segment
  with no words gets `speaker: null`.
- **Word times are computed whenever `channels` is sent**, because labels are
  per word; they are returned only if `word_timestamps=true`. Without
  `channels`, `word_timestamps=true` adds `words` and nothing else (no
  preprocessing, no speaker).
- **Word shape:** `start`, `end` rounded to ms, `word` with faster-whisper's
  leading space stripped, `probability` rounded to 3 places; plus `speaker`
  when `channels` is sent.
- **SRT:** returned inside the JSON as `"srt"` (not a separate endpoint or
  content type), so one request gives both. One cue per segment; the segment's
  speaker in brackets starts the line (`[ch3] ...`); empty segments skipped;
  internal newlines collapsed. A segment with a speaker change inside it still
  carries one label — cue splitting at speaker changes is a possible next step.
- **Errors:** malformed `channels` → 422 `invalid_channels` before upload work;
  a channel number above the file's channel count → 422 `invalid_channels`
  from the worker, with the file's channel count in `detail`.

## Credits

- ivrit-ai/runpod-serverless (MIT, © 2024 ivrit.ai) — reference only, no code
  copied. Taken: apt `ffmpeg`; load with `local_files_only=True` from a
  pre-fetched copy.
