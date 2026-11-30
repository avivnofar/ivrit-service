# Tests

## Unit tests (no model)

```sh
pytest
```

`tests/test_api.py` replaces the model with `FakeEngine` (in `conftest.py`);
audio probing with PyAV is real. Covers request validation, the 100 MB and 2 h
limits, corrupt audio, requests during model load, load failure, the queue
limit, and that logs carry metadata but no transcript.

## Integration test (real model)

```sh
INTEGRATION_MODEL_PATH=/models/ivrit-ai--whisper-large-v3-turbo-ct2/72ad623a37947395efcc3933132353790e5a12f5 \
  pytest tests/test_integration.py -s
```

Skipped unless `INTEGRATION_MODEL_PATH` is set. Downloads the clip below on
first run into `tests/.cache/` (override with `INTEGRATION_CLIP_CACHE`) and
checks its sha256. With the turbo model it also asserts the word "עורב" appears
in the transcript.

### Sample clip

The clip is not committed; the test downloads it.

- **File:** [File:He-crow.ogg](https://commons.wikimedia.org/wiki/File:He-crow.ogg)
  on Wikimedia Commons — a Spoken Wikipedia recording of the Hebrew article
  "עורב" (crow).
- **Speaker / author:** Wikimedia user Benjli.
- **License:** [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **Direct URL:** https://upload.wikimedia.org/wikipedia/commons/c/c3/He-crow.ogg
- **Length:** 102.96 s, 1,363,042 bytes, Ogg Vorbis.
- **sha256:** `26d6d52486047296642937dcd67a8b4c5909af1bccd3aff5793dca183bcf055b`

Because the clip is only downloaded at test time and never redistributed, no
attribution file ships in the image; this README is the attribution.

## Benchmark

```sh
python -m scripts.benchmark <model_dir> <clip.ogg> [runs]
```

Prints the CPU name, RSS before/after load, seconds per audio minute and peak RSS.
