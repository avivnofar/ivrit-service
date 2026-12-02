"""Build one long synthetic Hebrew recording with a known reference.

Joins FLEURS he_il test clips (one per sentence, none from the baseline's
167-clip subset) with gaps of silence and low-level pink noise, so that VAD
on/off can be compared on long-form audio where every gap's position is known.

Inputs are the FLEURS files, read from disk (see docs/baseline.md):

    python eval/make_longform.py --tsv test.tsv --audio-dir audio/test --out-dir longform

Outputs in --out-dir (all outside the repo):

    longform.flac     16 kHz mono, 16-bit FLAC
    reference.txt     the clips' raw_transcription, one per line, in order
    sentences.csv     index, sentence_id, file, start_s, end_s, text
    gaps.csv          index, start_s, end_s, type (silence | long_silence |
                      block_silence | noise)
    meta.json         seed, counts, durations

FLEURS levels vary widely (about a third of the he_il test recordings are
below -45 dBFS RMS). --clip-dbfs brings every clip to one RMS level, with the
gain capped so that no peak goes above -1 dBFS.

Deterministic: the same inputs and --seed give byte-identical outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000

# Gap plan (seconds). The rest of the gaps are short silences.
SHORT_SILENCE = (0.5, 4.0)
LONG_SILENCE = (8.0, 15.0)
N_LONG = 10
BLOCK_SILENCE_S = 60.0
N_BLOCK = 1
NOISE = (3.0, 10.0)
N_NOISE = 5
NOISE_DBFS = -40.0

# A clip whose reference needs more than this many characters per second of
# audio cannot hold the whole sentence (FLEURS has a few cut-off recordings,
# e.g. a 0.84 s clip with a full-sentence reference). Hebrew read speech is
# ~12-16 chars/s.
MAX_CHARS_PER_S = 25.0
MIN_CLIP_S = 1.0
PEAK_CEILING_DBFS = -1.0


@dataclass(frozen=True)
class Row:
    sentence_id: str
    file: str
    text: str
    num_samples: int

    @property
    def duration_s(self) -> float:
        return self.num_samples / SR


def unquote(field: str) -> str:
    """FLEURS TSVs keep CSV-style quotes around fields that contain commas."""
    if len(field) >= 2 and field[0] == field[-1] == '"':
        return field[1:-1].replace('""', '"')
    return field


def read_tsv(path: Path) -> list[Row]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [Row(r[0], r[1], unquote(r[2]), int(r[5])) for r in rows]


def _file_hash(row: Row) -> str:
    return hashlib.sha256(row.file.encode()).hexdigest()


def baseline_subset_ids(rows: list[Row], minutes: float = 25.0) -> set[str]:
    """Sentence ids of the baseline subset (docs/baseline.md, "Subset rule")."""
    seen: set[str] = set()
    total = 0.0
    for r in sorted(rows, key=_file_hash):
        if r.sentence_id in seen:
            continue
        seen.add(r.sentence_id)
        total += r.duration_s
        if total >= minutes * 60:
            break
    return seen


def plausible(row: Row) -> bool:
    return row.duration_s >= MIN_CLIP_S and len(row.text) / row.duration_s <= MAX_CHARS_PER_S


def select_clips(rows: list[Row], exclude: set[str], speech_s: float, rng: random.Random) -> list[Row]:
    """One plausible recording per sentence not in `exclude`, in seeded random
    order, until the speech total reaches `speech_s`."""
    per_sentence: dict[str, Row] = {}
    for r in sorted(rows, key=_file_hash):
        if r.sentence_id in exclude or r.sentence_id in per_sentence or not plausible(r):
            continue
        per_sentence[r.sentence_id] = r
    pool = [per_sentence[k] for k in sorted(per_sentence)]
    rng.shuffle(pool)
    chosen, total = [], 0.0
    for r in pool:
        chosen.append(r)
        total += r.duration_s
        if total >= speech_s:
            return chosen
    raise ValueError(f"only {total:.0f} s of eligible speech, need {speech_s:.0f} s")


def plan_gaps(n_gaps: int, rng: random.Random) -> list[tuple[str, float]]:
    """(type, seconds) for each gap between consecutive clips."""
    n_special = N_LONG + N_BLOCK + N_NOISE
    if n_gaps < n_special:
        raise ValueError(f"need at least {n_special} gaps, have {n_gaps}")
    special = rng.sample(range(n_gaps), n_special)
    kinds = {i: "long_silence" for i in special[:N_LONG]}
    kinds.update({i: "block_silence" for i in special[N_LONG:N_LONG + N_BLOCK]})
    kinds.update({i: "noise" for i in special[N_LONG + N_BLOCK:]})
    plan = []
    for i in range(n_gaps):
        kind = kinds.get(i, "silence")
        if kind == "silence":
            secs = rng.uniform(*SHORT_SILENCE)
        elif kind == "long_silence":
            secs = rng.uniform(*LONG_SILENCE)
        elif kind == "block_silence":
            secs = BLOCK_SILENCE_S
        else:
            secs = rng.uniform(*NOISE)
        plan.append((kind, round(secs, 3)))
    return plan


def pink_noise(n: int, rng: np.random.Generator, dbfs: float = NOISE_DBFS) -> np.ndarray:
    """1/f noise scaled to an RMS of `dbfs` (relative to full scale 1.0)."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.arange(len(spectrum), dtype=np.float64)
    freqs[0] = 1.0
    noise = np.fft.irfft(spectrum / np.sqrt(freqs), n)
    noise -= noise.mean()
    noise *= 10 ** (dbfs / 20) / np.sqrt(np.mean(noise ** 2))
    return noise.astype(np.float32)


def rms_dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64)))))


def level(audio: np.ndarray, target_dbfs: float) -> tuple[np.ndarray, float]:
    """Scale `audio` to an RMS of `target_dbfs`, capped by PEAK_CEILING_DBFS. Returns (audio, gain_db)."""
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak == 0.0:
        return audio, 0.0
    gain_db = min(target_dbfs - rms_dbfs(audio), PEAK_CEILING_DBFS - 20 * np.log10(peak))
    return (audio * np.float32(10 ** (gain_db / 20))).astype(np.float32), round(float(gain_db), 2)


def decode(path: Path) -> np.ndarray:
    """Any audio file -> 16 kHz mono float32."""
    import av

    out = []
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for frame in container.decode(audio=0):
            out.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        out.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def write_flac(path: Path, audio: np.ndarray) -> None:
    import av

    pcm = (np.clip(audio, -1.0, 32767 / 32768) * 32768).astype("<i2")
    with av.open(str(path), "w", format="flac") as container:
        stream = container.add_stream("flac", rate=SR, layout="mono")
        stream.format = "s16"
        step = SR * 10
        for start in range(0, len(pcm), step):
            frame = av.AudioFrame.from_ndarray(pcm[None, start:start + step], format="s16", layout="mono")
            frame.sample_rate = SR
            frame.pts = start
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def build(rows: list[Row], audio_dir: Path, out_dir: Path, seed: int, speech_min: float,
          exclude_min: float = 25.0, clip_dbfs: float | None = None, load=decode) -> dict:
    rng = random.Random(seed)
    clips = select_clips(rows, baseline_subset_ids(rows, exclude_min), speech_min * 60, rng)
    gaps = plan_gaps(len(clips) - 1, rng)
    noise_rng = np.random.default_rng(seed)

    parts, sentences, gap_rows = [], [], []
    pos = 0
    clipped = 0
    gains = []
    for i, clip in enumerate(clips):
        audio = load(audio_dir / clip.file)
        if clip_dbfs is not None:
            audio, gain_db = level(audio, clip_dbfs)
            gains.append(gain_db)
        clipped += int(np.count_nonzero(np.abs(audio) > 1.0))
        sentences.append((i, clip.sentence_id, clip.file, pos / SR, (pos + len(audio)) / SR, clip.text))
        parts.append(audio)
        pos += len(audio)
        if i < len(gaps):
            kind, secs = gaps[i]
            n = round(secs * SR)
            gap = pink_noise(n, noise_rng) if kind == "noise" else np.zeros(n, np.float32)
            gap_rows.append((i, pos / SR, (pos + n) / SR, kind))
            parts.append(gap)
            pos += n
    audio = np.concatenate(parts)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_flac(out_dir / "longform.flac", audio)
    (out_dir / "reference.txt").write_text("".join(s[5] + "\n" for s in sentences), encoding="utf-8")
    with open(out_dir / "sentences.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "sentence_id", "file", "start_s", "end_s", "text"])
        w.writerows((i, sid, fn, f"{a:.3f}", f"{b:.3f}", t) for i, sid, fn, a, b, t in sentences)
    with open(out_dir / "gaps.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "start_s", "end_s", "type"])
        w.writerows((i, f"{a:.3f}", f"{b:.3f}", k) for i, a, b, k in gap_rows)

    by_type: dict[str, dict] = {}
    for _, a, b, k in gap_rows:
        t = by_type.setdefault(k, {"count": 0, "seconds": 0.0})
        t["count"] += 1
        t["seconds"] = round(t["seconds"] + b - a, 3)
    meta = {
        "seed": seed,
        "clips": len(clips),
        "speech_s": round(sum(b - a for _, _, _, a, b, _ in sentences), 3),
        "total_s": round(len(audio) / SR, 3),
        "gaps": by_type,
        "noise_dbfs": NOISE_DBFS,
        "clip_dbfs": clip_dbfs,
        "clip_gain_db": {"min": min(gains), "max": max(gains)} if gains else None,
        "samples_clipped": clipped,
        "excluded_baseline_sentences": len(baseline_subset_ids(rows, exclude_min)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", type=Path, required=True, help="FLEURS data/he_il/test.tsv")
    ap.add_argument("--audio-dir", type=Path, required=True, help="directory of the extracted test WAVs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--speech-min", type=float, default=20.0, help="minutes of speech (default 20)")
    ap.add_argument("--exclude-min", type=float, default=25.0,
                    help="size of the baseline subset whose sentences are left out (default 25)")
    ap.add_argument("--clip-dbfs", type=float, default=None,
                    help="bring every clip to this RMS level (e.g. -20); default: keep FLEURS levels")
    args = ap.parse_args(argv)
    meta = build(read_tsv(args.tsv), args.audio_dir, args.out_dir, args.seed, args.speech_min, args.exclude_min,
                 args.clip_dbfs)
    json.dump(meta, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
