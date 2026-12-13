"""Multichannel preprocessing and speaker-by-channel labelling.

For a recording where each speaker has their own microphone channel, the
request names those channels (1-based). We decode once and, in the same pass:

- build a mono mix = plain sum of the named channels (same as the
  `pan=mono|c0=c1+c2+c5` used in T5), resampled to 16 kHz;
- run that mix through dynaudnorm with T8's tuned values, so quiet speakers
  are not lost to faster-whisper's whole-file log-mel clamp (see
  docs/baseline.md, "Quiet speech in long recordings");
- keep per-channel energy in 10 ms frames, taken from the raw channels before
  the downmix, for labelling words afterwards.

Everything runs through PyAV's bundled FFmpeg; no ffmpeg CLI, no extra package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from av.filter import Graph

SAMPLE_RATE = 16000
FRAME = 160  # samples per energy frame: 10 ms at 16 kHz
DYNAUDNORM = "dynaudnorm=f=500:g=11:p=0.95:m=100"  # T8's tuned values (PR #9)
OVERLAP_DB = 3.0
OVERLAP = "overlap"
CHUNK = SAMPLE_RATE * 10  # samples pushed into the filter graph at a time


class InvalidChannels(Exception):
    """The request names a channel the file does not have."""


@dataclass
class Prepared:
    audio: np.ndarray  # mono float32, 16 kHz, after dynaudnorm
    energy: np.ndarray  # (len(channels), n_frames) mean square per 10 ms frame
    channels: tuple[int, ...]  # 1-based, as requested

    @property
    def labels(self) -> list[str]:
        return [f"ch{c}" for c in self.channels]


class _Normalizer:
    """One FFmpeg audio filter ("name=args") over a stream of mono float32 chunks."""

    def __init__(self, spec: str = DYNAUDNORM):
        name, _, args = spec.partition("=")
        self.graph = Graph()
        src = self.graph.add_abuffer(format="flt", sample_rate=SAMPLE_RATE, layout="mono")
        norm = self.graph.add(name, args or None)
        sink = self.graph.add("abuffersink")
        src.link_to(norm)
        norm.link_to(sink)
        self.graph.configure()
        self.pts = 0
        self.out: list[np.ndarray] = []

    def push(self, samples: np.ndarray | None) -> None:
        if samples is None:
            self.graph.push(None)
        else:
            frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1).astype(np.float32), format="flt", layout="mono")
            frame.sample_rate = SAMPLE_RATE
            frame.pts = self.pts
            self.pts += samples.shape[-1]
            self.graph.push(frame)
        self._drain()

    def _drain(self) -> None:
        while True:
            try:
                self.out.append(self.graph.pull().to_ndarray().reshape(-1).astype(np.float32))
            except (av.BlockingIOError, av.EOFError):
                return

    def result(self) -> np.ndarray:
        return np.concatenate(self.out) if self.out else np.zeros(0, np.float32)


def prepare(path: Path, channels: tuple[int, ...], normalize: str = DYNAUDNORM) -> Prepared:
    """Decode `path`, mix `channels` to normalised mono and measure each channel."""
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        n_channels = stream.codec_context.channels
        bad = [c for c in channels if not 1 <= c <= n_channels]
        if bad:
            raise InvalidChannels(f"file has {n_channels} channel(s); requested {bad}")
        idx = [c - 1 for c in channels]
        # Planar float keeps one row per channel; the input layout is kept, so
        # channel N here is channel N in the file.
        resampler = av.AudioResampler(format="fltp", layout=stream.layout, rate=SAMPLE_RATE)
        norm = _Normalizer(normalize)
        energy_parts: list[np.ndarray] = []
        carry = np.zeros((len(idx), 0), np.float32)
        pending: list[np.ndarray] = []
        pending_len = 0

        def take(block: np.ndarray) -> None:
            nonlocal carry, pending_len
            sel = np.concatenate([carry, block[idx]], axis=1)
            whole = sel.shape[1] // FRAME * FRAME
            if whole:
                frames = sel[:, :whole].reshape(len(idx), -1, FRAME)
                energy_parts.append(np.mean(frames.astype(np.float64) ** 2, axis=2).astype(np.float32))
            carry = sel[:, whole:]
            pending.append(block[idx].sum(axis=0))
            pending_len += block.shape[1]

        def flush(final: bool = False) -> None:
            nonlocal pending_len
            if pending and (final or pending_len >= CHUNK):
                norm.push(np.concatenate(pending))
                pending.clear()
                pending_len = 0

        for frame in container.decode(stream):
            frame.pts = None
            for out in resampler.resample(frame):
                take(out.to_ndarray())
                flush()
        for out in resampler.resample(None):
            take(out.to_ndarray())
        flush(final=True)
        if carry.shape[1]:
            energy_parts.append(np.mean(carry.astype(np.float64) ** 2, axis=1, keepdims=True).astype(np.float32))
        norm.push(None)

    energy = np.concatenate(energy_parts, axis=1) if energy_parts else np.zeros((len(idx), 0), np.float32)
    return Prepared(audio=norm.result(), energy=energy, channels=tuple(channels))


def word_speaker(prepared: Prepared, start: float, end: float) -> str | None:
    """Label of the loudest channel during [start, end), or "overlap" if the top
    two are within OVERLAP_DB. None when there is no audio under the word."""
    n = prepared.energy.shape[1]
    if n == 0:
        return None
    a = min(max(int(math.floor(start * SAMPLE_RATE / FRAME)), 0), n - 1)
    b = min(max(int(math.ceil(end * SAMPLE_RATE / FRAME)), a + 1), n)
    ms = prepared.energy[:, a:b].mean(axis=1)
    db = 10 * np.log10(ms + 1e-12)
    labels = prepared.labels
    if len(labels) == 1:
        return labels[0]
    order = np.argsort(db)[::-1]
    if db[order[0]] - db[order[1]] < OVERLAP_DB:
        return OVERLAP
    return labels[order[0]]


def segment_speaker(word_labels: list[str | None]) -> str | None:
    """Majority label of a segment's words. Ties go to the label reached first."""
    counts: dict[str, int] = {}
    for label in word_labels:
        if label is not None:
            counts[label] = counts.get(label, 0) + 1
    if not counts:
        return None
    best = max(counts.values())
    return next(label for label in counts if counts[label] == best)


def parse_channels(raw: str) -> tuple[int, ...]:
    """'2,3,6' -> (2, 3, 6). Raises ValueError on anything else."""
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p.isdigit() for p in parts):
        raise ValueError("channels must be comma-separated positive integers, e.g. 2,3,6")
    values = tuple(int(p) for p in parts)
    if any(v < 1 for v in values):
        raise ValueError("channels are 1-based")
    if len(set(values)) != len(values):
        raise ValueError("channels must not repeat")
    return values


def _ts(seconds: float) -> str:
    ms = max(int(round(seconds * 1000)), 0)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments: list[dict]) -> str:
    """One cue per segment; the segment's speaker, if any, starts the line."""
    cues = []
    for i, seg in enumerate((s for s in segments if s["text"]), start=1):
        text = " ".join(seg["text"].split())
        if seg.get("speaker"):
            text = f"[{seg['speaker']}] {text}"
        cues.append(f"{i}\n{_ts(seg['start'])} --> {_ts(seg['end'])}\n{text}\n")
    return "\n".join(cues)
