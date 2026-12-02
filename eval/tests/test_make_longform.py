"""make_longform.py on synthetic rows and tones; no FLEURS files needed."""

import csv
import hashlib
import json
import random

import numpy as np
import pytest

import make_longform as ml
from make_longform import Row


def _rows(n_sentences=40, recs=2, secs=8.0):
    rows = []
    for s in range(n_sentences):
        for k in range(recs):
            rows.append(Row(str(1000 + s), f"{s}_{k}.wav", f"משפט מספר {s}", int(secs * ml.SR)))
    return rows


def _tone(path):
    """Fake decoder: 8 s of a 220 Hz tone, matching the rows' num_samples."""
    n = int(8.0 * ml.SR)
    return (0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / ml.SR)).astype(np.float32)


def test_unquote():
    assert ml.unquote('"א, ב"') == "א, ב"
    assert ml.unquote('"he said ""hi"""') == 'he said "hi"'
    assert ml.unquote("plain") == "plain"


def test_read_tsv_unquotes(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text('7\tf.wav\t"א, ב."\tא ב\tא |\t32000\tMALE\n', encoding="utf-8")
    assert ml.read_tsv(p) == [Row("7", "f.wav", "א, ב.", 32000)]


def test_baseline_subset_matches_documented_rule():
    rows = _rows(300, recs=3, secs=9.0)
    # docs/baseline.md rule, written out independently
    seen, total = set(), 0.0
    for r in sorted(rows, key=lambda r: hashlib.sha256(r.file.encode()).hexdigest()):
        if r.sentence_id in seen:
            continue
        seen.add(r.sentence_id)
        total += r.num_samples / 16000
        if total >= 25 * 60:
            break
    assert ml.baseline_subset_ids(rows) == seen
    assert len(seen) == 167  # ceil(1500 / 9)


def test_select_excludes_one_per_sentence_and_implausible():
    rows = _rows(120)
    rows.append(Row("2000", "cut.wav", "משפט ארוך מאוד " * 5, int(0.84 * ml.SR)))  # cut-off recording
    exclude = {"1000", "1001"}
    chosen = ml.select_clips(rows, exclude, 10 * 60, random.Random(1))
    ids = [r.sentence_id for r in chosen]
    assert len(ids) == len(set(ids))
    assert not set(ids) & exclude
    assert "2000" not in ids
    assert sum(r.duration_s for r in chosen) >= 600
    assert sum(r.duration_s for r in chosen[:-1]) < 600


def test_select_raises_when_not_enough_speech():
    with pytest.raises(ValueError):
        ml.select_clips(_rows(5), set(), 3600, random.Random(1))


def test_plan_gaps_counts_and_ranges():
    plan = ml.plan_gaps(120, random.Random(3))
    kinds = [k for k, _ in plan]
    assert kinds.count("long_silence") == 10
    assert kinds.count("block_silence") == 1
    assert kinds.count("noise") == 5
    assert kinds.count("silence") == 104
    for k, s in plan:
        lo, hi = {"silence": ml.SHORT_SILENCE, "long_silence": ml.LONG_SILENCE,
                  "noise": ml.NOISE, "block_silence": (60.0, 60.0)}[k]
        assert lo <= s <= hi


def test_plan_gaps_too_few():
    with pytest.raises(ValueError):
        ml.plan_gaps(15, random.Random(0))


def test_pink_noise_level_and_slope():
    x = ml.pink_noise(10 * ml.SR, np.random.default_rng(0))
    assert ml.rms_dbfs(x) == pytest.approx(-40.0, abs=0.01)
    assert np.abs(x).max() < 0.1
    # pink: power per octave roughly constant, i.e. far more energy at low frequencies than white noise
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / ml.SR)
    low = p[(f >= 100) & (f < 200)].sum()
    high = p[(f >= 4000) & (f < 8000)].sum()
    assert 0.5 < low / high < 2.0


def test_flac_roundtrip(tmp_path):
    x = (0.5 * np.sin(2 * np.pi * 440 * np.arange(ml.SR * 3) / ml.SR)).astype(np.float32)
    ml.write_flac(tmp_path / "a.flac", x)
    y = ml.decode(tmp_path / "a.flac")
    assert len(y) == len(x)
    assert np.abs(y - x).max() < 1e-4


def _build(tmp_path, seed=7):
    out = tmp_path / f"out{seed}"
    meta = ml.build(_rows(200), tmp_path, out, seed, speech_min=10, exclude_min=5, load=_tone)
    return out, meta


def test_build_outputs_consistent(tmp_path):
    out, meta = _build(tmp_path)
    audio = ml.decode(out / "longform.flac")
    assert len(audio) / ml.SR == pytest.approx(meta["total_s"], abs=1e-3)

    sents = list(csv.DictReader(open(out / "sentences.csv", encoding="utf-8")))
    gaps = list(csv.DictReader(open(out / "gaps.csv", encoding="utf-8")))
    assert len(gaps) == len(sents) - 1 == meta["clips"] - 1
    assert (out / "reference.txt").read_text(encoding="utf-8").splitlines() == [s["text"] for s in sents]

    # sentences and gaps tile the file with no overlap
    edges = []
    for i, s in enumerate(sents):
        edges.append((float(s["start_s"]), float(s["end_s"]), "speech"))
        if i < len(gaps):
            edges.append((float(gaps[i]["start_s"]), float(gaps[i]["end_s"]), gaps[i]["type"]))
    assert edges[0][0] == 0.0
    for (a0, a1, _), (b0, _, _) in zip(edges, edges[1:]):
        assert a1 == pytest.approx(b0, abs=1e-3)
    assert edges[-1][1] == pytest.approx(meta["total_s"], abs=1e-3)

    # gaps hold what their type says
    for g in gaps:
        seg = audio[round(float(g["start_s"]) * ml.SR) + 1:round(float(g["end_s"]) * ml.SR) - 1]
        if g["type"] == "noise":
            assert ml.rms_dbfs(seg) == pytest.approx(-40.0, abs=0.5)
        else:
            assert np.abs(seg).max() == 0.0
    assert meta["gaps"]["block_silence"] == {"count": 1, "seconds": 60.0}
    assert meta["speech_s"] >= 600
    assert json.loads((out / "meta.json").read_text())["seed"] == 7


def test_build_is_deterministic(tmp_path):
    a, _ = _build(tmp_path, seed=7)
    b, _ = _build(tmp_path / "again", seed=7)
    for name in ["longform.flac", "reference.txt", "sentences.csv", "gaps.csv", "meta.json"]:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    c, _ = _build(tmp_path, seed=8)
    assert (a / "gaps.csv").read_bytes() != (c / "gaps.csv").read_bytes()


def test_level_hits_target_rms():
    x = (0.001 * np.sin(2 * np.pi * 300 * np.arange(ml.SR) / ml.SR)).astype(np.float32)  # about -63 dBFS
    y, gain = ml.level(x, -20.0)
    assert ml.rms_dbfs(y) == pytest.approx(-20.0, abs=0.01)
    assert gain == pytest.approx(-20.0 - ml.rms_dbfs(x), abs=0.01)


def test_level_is_peak_limited():
    x = np.zeros(ml.SR, np.float32)
    x[100] = 0.01  # one click: reaching -20 dBFS RMS would need a peak far above full scale
    y, gain = ml.level(x, -20.0)
    assert 20 * np.log10(np.abs(y).max()) == pytest.approx(ml.PEAK_CEILING_DBFS, abs=0.01)
    assert ml.rms_dbfs(y) < -20.0
    assert ml.level(np.zeros(10, np.float32), -20.0)[1] == 0.0


def test_build_with_clip_dbfs(tmp_path):
    def quiet_or_loud(path):
        amp = 0.001 if path.name.startswith(("1", "3", "5")) else 0.3
        return (amp * np.sin(2 * np.pi * 220 * np.arange(8 * ml.SR) / ml.SR)).astype(np.float32)

    out = tmp_path / "lvl"
    meta = ml.build(_rows(200), tmp_path, out, 7, speech_min=10, exclude_min=5, clip_dbfs=-20.0, load=quiet_or_loud)
    audio = ml.decode(out / "longform.flac")
    for s in csv.DictReader(open(out / "sentences.csv", encoding="utf-8")):
        seg = audio[round(float(s["start_s"]) * ml.SR):round(float(s["end_s"]) * ml.SR)]
        assert ml.rms_dbfs(seg) == pytest.approx(-20.0, abs=0.1)
    assert meta["clip_dbfs"] == -20.0
    assert meta["clip_gain_db"]["max"] > 40 > meta["clip_gain_db"]["min"]
