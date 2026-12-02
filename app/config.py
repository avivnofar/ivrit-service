"""Runtime settings, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Pinned model. Change both together, then re-run model-fetch.
DEFAULT_MODEL_ID = "ivrit-ai/whisper-large-v3-turbo-ct2"
DEFAULT_MODEL_REVISION = "72ad623a37947395efcc3933132353790e5a12f5"


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    """Strict true/false (any case). Anything else, including empty, fails startup."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value not in ("true", "false"):
        raise ValueError(f"{name} must be true or false, got {raw!r}")
    return value == "true"


@dataclass(frozen=True)
class Settings:
    model_id: str = field(default_factory=lambda: os.environ.get("MODEL_ID", DEFAULT_MODEL_ID))
    model_revision: str = field(
        default_factory=lambda: os.environ.get("MODEL_REVISION", DEFAULT_MODEL_REVISION)
    )
    models_dir: Path = field(default_factory=lambda: Path(os.environ.get("MODELS_DIR", "/models")))
    compute_type: str = field(default_factory=lambda: os.environ.get("COMPUTE_TYPE", "int8"))
    # 0 lets CTranslate2 use every core it can see.
    cpu_threads: int = field(default_factory=lambda: _int("CPU_THREADS", 0))
    max_upload_bytes: int = field(default_factory=lambda: _int("MAX_UPLOAD_BYTES", 100 * 1024 * 1024))
    max_duration_s: int = field(default_factory=lambda: _int("MAX_DURATION_S", 2 * 60 * 60))
    # Requests allowed to wait behind the one being processed. Beyond this: 503.
    queue_max: int = field(default_factory=lambda: _int("QUEUE_MAX", 8))
    # vad_filter for requests that do not send one. A request's own value wins.
    vad_filter_default: bool = field(default_factory=lambda: _bool("VAD_FILTER_DEFAULT", True))
    log_dir: Path = field(default_factory=lambda: Path(os.environ.get("LOG_DIR", "/logs")))
    tmp_dir: Path | None = field(
        default_factory=lambda: Path(os.environ["UPLOAD_TMP_DIR"]) if os.environ.get("UPLOAD_TMP_DIR") else None
    )

    # Explicit model directory; overrides the /models/<org>--<name>/<sha> layout.
    model_path_override: Path | None = field(
        default_factory=lambda: Path(os.environ["MODEL_PATH"]) if os.environ.get("MODEL_PATH") else None
    )

    @property
    def model_path(self) -> Path:
        """Where model-fetch puts the pinned revision: /models/<org>--<name>/<sha>."""
        if self.model_path_override is not None:
            return self.model_path_override
        return self.models_dir / self.model_id.replace("/", "--") / self.model_revision
