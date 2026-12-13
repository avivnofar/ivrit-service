"""Model loading, audio probing and transcription.

Loading goes through the official `ivrit` package. Transcription calls the
underlying faster-whisper model directly, because ivrit 0.2.7's
FasterWhisperModel.transcribe forwards only `language` and `word_timestamps`
to faster-whisper — `beam_size`, `vad_filter` and `hotwords` would be dropped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import av

from . import audio
from .audio import InvalidChannels
from .config import Settings

log = logging.getLogger("ivrit_service.engine")

REVISION_MARKER = ".revision"


class InvalidAudio(Exception):
    """The upload is not decodable audio."""


class AudioTooLong(Exception):
    def __init__(self, duration_s: float, limit_s: int):
        super().__init__(f"audio is {duration_s:.0f}s, limit is {limit_s}s")
        self.duration_s = duration_s
        self.limit_s = limit_s


class ModelNotFound(Exception):
    pass


@dataclass(frozen=True)
class Options:
    language: str
    beam_size: int
    vad_filter: bool
    hotwords: str | None
    word_timestamps: bool = False
    # 1-based speaker channels. When set: mono = sum of these channels +
    # dynaudnorm, and every word/segment gets a speaker label.
    channels: tuple[int, ...] | None = None


class Engine(Protocol):
    def load(self) -> None: ...
    def transcribe(self, path: Path, options: Options) -> dict: ...


def probe_duration(path: Path, limit_s: int) -> float:
    """Return the audio duration in seconds without decoding the audio.

    Raises InvalidAudio if the file has no readable audio stream. When the
    container carries no duration, packet durations are summed (demux only),
    stopping as soon as the limit is passed.
    """
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise InvalidAudio("no audio stream")
            if container.duration and container.duration > 0:
                return container.duration / av.time_base
            stream = container.streams.audio[0]
            if stream.duration and stream.time_base:
                return float(stream.duration * stream.time_base)
            total = 0.0
            for packet in container.demux(stream):
                if packet.duration and packet.time_base:
                    total += float(packet.duration * packet.time_base)
                if total > limit_s:
                    break
            if total <= 0:
                raise InvalidAudio("could not determine audio duration")
            return total
    except InvalidAudio:
        raise
    except (av.FFmpegError, OSError, ValueError, UnicodeDecodeError) as exc:
        raise InvalidAudio(f"unreadable audio: {type(exc).__name__}") from exc


class WhisperEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None

    def load(self) -> None:
        path = self.settings.model_path
        if not (path / "model.bin").is_file():
            raise ModelNotFound(f"no model at {path}; run the model-fetch service first")
        marker = path / REVISION_MARKER
        if marker.is_file() and marker.read_text().strip() != self.settings.model_revision:
            raise ModelNotFound(
                f"{path} holds revision {marker.read_text().strip()}, expected {self.settings.model_revision}"
            )

        import ivrit

        wrapper = ivrit.load_model(
            engine="faster-whisper",
            model=str(path),
            device="cpu",
            compute_type=self.settings.compute_type,
            cpu_threads=self.settings.cpu_threads,
            local_files_only=True,
        )
        self._model = wrapper.model_object

    def transcribe(self, path: Path, options: Options) -> dict:
        if self._model is None:
            raise RuntimeError("model not loaded")
        prepared = None
        try:
            if options.channels:
                prepared = audio.prepare(path, options.channels)
            segments, info = self._model.transcribe(
                prepared.audio if prepared is not None else str(path),
                language=options.language,
                beam_size=options.beam_size,
                vad_filter=options.vad_filter,
                hotwords=options.hotwords or None,
                # Speaker labels are per word, so channels need word times
                # even when the caller does not ask to see them.
                word_timestamps=options.word_timestamps or prepared is not None,
            )
        except InvalidChannels:
            raise
        except (av.FFmpegError, OSError, ValueError, IndexError) as exc:
            raise InvalidAudio(f"audio could not be decoded: {type(exc).__name__}") from exc

        # faster-whisper decodes the whole file before returning `info`, and
        # skips undecodable frames. Recheck against what it actually decoded.
        if info.duration <= 0:
            raise InvalidAudio("no decodable audio")
        if info.duration > self.settings.max_duration_s:
            raise AudioTooLong(info.duration, self.settings.max_duration_s)

        out = []
        for s in segments:
            seg = {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
            words = [
                {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip(),
                 "probability": round(w.probability, 3)}
                for w in (s.words or [])
            ]
            if prepared is not None:
                for w in words:
                    w["speaker"] = audio.word_speaker(prepared, w["start"], w["end"])
                seg["speaker"] = audio.segment_speaker([w["speaker"] for w in words])
            if options.word_timestamps:
                seg["words"] = words
            out.append(seg)
        return {
            "text": " ".join(s["text"] for s in out if s["text"]),
            "segments": out,
            "duration_s": round(info.duration, 3),
        }
