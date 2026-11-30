"""One-shot: download the pinned model revision into the models volume.

Run by the `model-fetch` compose service. Safe to re-run: an existing
complete download is left alone, an interrupted one resumes.
"""

from __future__ import annotations

import logging
import shutil
import sys

from huggingface_hub import snapshot_download

from .config import Settings
from .engine import REVISION_MARKER
from .logging_setup import setup_logging

log = logging.getLogger("ivrit_service.fetch")


def main() -> int:
    settings = Settings()
    setup_logging(settings.log_dir)
    target = settings.model_path
    fields = {"model": settings.model_id, "revision": settings.model_revision, "path": str(target)}

    if (target / REVISION_MARKER).is_file():
        log.info("model_already_present", extra={"fields": fields})
        return 0

    partial = target.with_name(target.name + ".partial")
    log.info("model_fetch_start", extra={"fields": fields})
    snapshot_download(
        repo_id=settings.model_id,
        revision=settings.model_revision,
        local_dir=partial,
        allow_patterns=["*.json", "*.bin", "*.txt", "README.md"],
    )
    (partial / REVISION_MARKER).write_text(settings.model_revision + "\n")
    if target.exists():
        shutil.rmtree(target)
    partial.rename(target)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    log.info("model_fetch_done", extra={"fields": {**fields, "bytes": size}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
