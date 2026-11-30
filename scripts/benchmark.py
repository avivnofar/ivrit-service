"""Measure model RAM and speed on this machine.

    python -m scripts.benchmark /models/<org>--<name>/<sha> clip.ogg

Prints RSS after load, peak RSS, and processing seconds per audio minute.
Linux only (reads /proc).
"""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

from app.config import Settings
from app.engine import Options, WhisperEngine


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def cpu_name() -> str:
    # ARM /proc/cpuinfo has no model name; lscpu decodes the part number.
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def main(model_path: str, clip: str, runs: int = 2) -> None:
    settings = Settings(model_path_override=Path(model_path))
    engine = WhisperEngine(settings)
    print(f"cpu={cpu_name()} machine={platform.machine()} cores={os.cpu_count()} python={platform.python_version()}")
    print(f"rss_before_load_mb={rss_mb():.0f}")
    t0 = time.monotonic()
    engine.load()
    print(f"load_s={time.monotonic() - t0:.1f} rss_after_load_mb={rss_mb():.0f}")
    for i in range(runs):
        t0 = time.monotonic()
        result = engine.transcribe(Path(clip), Options("he", 5, True, None))
        took = time.monotonic() - t0
        print(f"run={i + 1} audio_s={result['duration_s']:.1f} processing_s={took:.1f} "
              f"s_per_audio_min={took / result['duration_s'] * 60:.1f} rss_mb={rss_mb():.0f}")
    print(f"peak_rss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
