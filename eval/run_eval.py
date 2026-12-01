"""Score ivrit-service against a manifest of recordings with known transcripts.

    python eval/run_eval.py manifest.csv --url http://ivrit:8000 --out results.csv

The manifest is a UTF-8 CSV with a header row and two columns, ``audio_path``
and ``reference_text``. Relative audio paths are resolved against the
manifest's own directory. Every file is sent to ``POST {url}/transcribe`` one
at a time (the service has a single worker, so parallel requests only queue).

Scores use :func:`normalize.normalize_hebrew` on both sides. Overall WER/CER
are corpus-level: total edits divided by total reference words/characters,
not the mean of per-file rates, so long files weigh more than short ones.
Files that fail (HTTP error, timeout, missing file) are listed and left out of
the overall scores.

Each row is written to the results CSV (and flushed) as soon as it is scored,
so a run that dies part-way keeps everything done so far. ``--resume`` skips
audio files that already have an ``ok`` row in that CSV, retries the ones that
failed, and reports the summary over every row in the file. ``--max-files N``
stops after N new files, to cut a long run into chunks.

``--vad-filter true|false`` and ``--beam-size N`` are sent as the service's
form fields of the same name; left out, they are not sent and the service's
defaults apply. They are not recorded in the results CSV, so use a separate
``--out`` per setting.

Audio never belongs in this repo; keep the manifest and recordings outside it.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import httpx

from normalize import normalize_hebrew

RETRYABLE = {"model_loading", "queue_full"}


@dataclass
class Row:
    audio_path: str
    status: str = "ok"            # ok | error
    error: str = ""
    http_status: int | None = None
    audio_s: float | None = None  # duration_s from the service, if it returned one
    processing_s: float | None = None
    ref_words: int = 0
    word_errors: int = 0
    wer: float | None = None
    ref_chars: int = 0
    char_errors: int = 0
    cer: float | None = None
    reference_norm: str = ""
    hypothesis_norm: str = ""
    hypothesis: str = ""


def edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance (substitutions + deletions + insertions).

    Bit-parallel (Myers 1999, in Hyyrö's form for global distance): one column
    of the DP table is held as bits of a Python int, so the loop runs once per
    token of the longer sequence. A ~40k-character transcript takes well under
    a second instead of hours with the O(n*m) cell-by-cell table.
    """
    # Common prefix/suffix never costs anything; drop it.
    lo = 0
    while lo < len(ref) and lo < len(hyp) and ref[lo] == hyp[lo]:
        lo += 1
    hi_r, hi_h = len(ref), len(hyp)
    while hi_r > lo and hi_h > lo and ref[hi_r - 1] == hyp[hi_h - 1]:
        hi_r, hi_h = hi_r - 1, hi_h - 1
    a, b = ref[lo:hi_r], hyp[lo:hi_h]
    if len(a) > len(b):
        a, b = b, a  # bits for the shorter one, iterate over the longer one
    m = len(a)
    if m == 0:
        return len(b)

    peq: dict = {}
    for i, tok in enumerate(a):
        peq[tok] = peq.get(tok, 0) | (1 << i)
    mask, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, dist = mask, 0, m
    for tok in b:
        eq = peq.get(tok, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh
        if ph & top:
            dist += 1
        elif mh & top:
            dist -= 1
        ph = (ph << 1) | 1
        mh <<= 1
        pv = (mh | ~(xv | ph)) & mask
        mv = ph & xv
    return dist


def _rate(errors: int, total: int) -> float | None:
    if total:
        return errors / total
    return 0.0 if errors == 0 else None  # empty reference: undefined unless hypothesis is empty too


def score(reference: str, hypothesis: str, row: Row) -> Row:
    ref, hyp = normalize_hebrew(reference), normalize_hebrew(hypothesis)
    row.reference_norm, row.hypothesis_norm = ref, hyp
    ref_w, hyp_w = ref.split(), hyp.split()
    row.ref_words, row.word_errors = len(ref_w), edit_distance(ref_w, hyp_w)
    row.ref_chars, row.char_errors = len(ref), edit_distance(list(ref), list(hyp))
    row.wer, row.cer = _rate(row.word_errors, row.ref_words), _rate(row.char_errors, row.ref_chars)
    return row


def read_manifest(path: Path) -> list[tuple[Path, str]]:
    # utf-8-sig: spreadsheet apps prepend a BOM when saving Hebrew CSV
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"audio_path", "reference_text"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: missing column(s): {', '.join(sorted(missing))}")
        entries = []
        for n, rec in enumerate(reader, start=2):
            audio = (rec["audio_path"] or "").strip()
            if not audio:
                raise SystemExit(f"{path}:{n}: empty audio_path")
            p = Path(audio)
            entries.append((p if p.is_absolute() else path.parent / p, rec["reference_text"] or ""))
    if not entries:
        raise SystemExit(f"{path}: no rows")
    return entries


def transcribe(client: httpx.Client, url: str, audio: Path, language: str,
               retries: int, sleep=time.sleep, options: dict | None = None) -> dict:
    """POST one file. Retries only on 503 model_loading / queue_full, honouring Retry-After.

    ``options`` holds extra form fields (``vad_filter``, ``beam_size``); a field
    that is not given is not sent, so the service's own default applies.
    """
    data = {"language": language, **(options or {})}
    for attempt in range(retries + 1):
        with audio.open("rb") as f:
            resp = client.post(f"{url}/transcribe", files={"file": (audio.name, f)}, data=data)
        if resp.status_code == 200:
            return resp.json()
        try:
            code = resp.json().get("error", "")
        except ValueError:
            code = ""
        if resp.status_code == 503 and code in RETRYABLE and attempt < retries:
            sleep(float(resp.headers.get("Retry-After", "30")))
            continue
        raise HttpFailure(resp.status_code, code or resp.text[:200])
    raise AssertionError("unreachable")


class HttpFailure(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


def evaluate(entries, client: httpx.Client, url: str, language: str, retries: int = 3,
             sleep=time.sleep, log=print, on_row=None, options: dict | None = None) -> list[Row]:
    rows = []
    for i, (audio, reference) in enumerate(entries, 1):
        row = Row(audio_path=str(audio))
        try:
            if not audio.is_file():
                raise FileNotFoundError(f"not found: {audio}")
            data = transcribe(client, url, audio, language, retries, sleep, options)
            row.http_status = 200
            row.hypothesis = data.get("text", "")
            row.processing_s = data.get("processing_s")
            row.audio_s = data.get("duration_s")
            score(reference, row.hypothesis, row)
        except HttpFailure as exc:
            row.status, row.error, row.http_status = "error", str(exc), exc.status
        except (OSError, httpx.HTTPError, ValueError) as exc:
            row.status, row.error = "error", f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if on_row is not None:
            on_row(row)
        log(f"[{i}/{len(entries)}] {_line(row)}")
    return rows


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.2f}%"


def _line(row: Row) -> str:
    if row.status != "ok":
        return f"{row.audio_path}  ERROR {row.error}"
    return (f"{row.audio_path}  WER {_pct(row.wer)}  CER {_pct(row.cer)}  "
            f"audio {row.audio_s if row.audio_s is not None else 'n/a'} s  "
            f"processing {row.processing_s} s")


def summarize(rows: list[Row]) -> dict:
    ok = [r for r in rows if r.status == "ok"]
    words, w_err = sum(r.ref_words for r in ok), sum(r.word_errors for r in ok)
    chars, c_err = sum(r.ref_chars for r in ok), sum(r.char_errors for r in ok)
    audio = [r.audio_s for r in ok if r.audio_s is not None]
    return {
        "files": len(rows), "ok": len(ok), "failed": len(rows) - len(ok),
        # nothing scored -> n/a, not 0%
        "wer": _rate(w_err, words) if ok else None, "cer": _rate(c_err, chars) if ok else None,
        "ref_words": words, "word_errors": w_err, "ref_chars": chars, "char_errors": c_err,
        "audio_s": round(sum(audio), 3), "audio_s_missing": len(ok) - len(audio),
        "processing_s": round(sum(r.processing_s or 0 for r in ok), 3),
    }


FIELDS = [f.name for f in fields(Row)]
_INT = {"http_status", "ref_words", "word_errors", "ref_chars", "char_errors"}
_FLOAT = {"audio_s", "processing_s", "wer", "cer"}


def _csv_dict(r: Row) -> dict:
    return {n: ("" if getattr(r, n) is None else getattr(r, n)) for n in FIELDS}


def write_results(rows: list[Row], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(_csv_dict(r))
    os.replace(tmp, path)


def read_results(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f"{path}: not a results file from this script (columns differ)")
        rows = []
        for rec in reader:
            row = Row(audio_path=rec["audio_path"])
            for n in FIELDS[1:]:
                v = rec[n]
                if n in _INT:
                    v = int(v) if v != "" else (None if n == "http_status" else 0)
                elif n in _FLOAT:
                    v = float(v) if v != "" else None
                setattr(row, n, v)
            rows.append(row)
        return rows


class ResultsWriter:
    """Appends one row at a time and flushes it to disk before the next file."""

    def __init__(self, path: Path, keep: list[Row]):
        write_results(keep, path)  # header plus rows carried over from a previous run
        self._f = path.open("a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)

    def __call__(self, row: Row) -> None:
        self._w.writerow(_csv_dict(row))
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self._f.close()


def format_summary(s: dict) -> str:
    lines = [
        f"files: {s['files']}  ok: {s['ok']}  failed: {s['failed']}",
        f"WER: {_pct(s['wer'])}  ({s['word_errors']} errors / {s['ref_words']} reference words)",
        f"CER: {_pct(s['cer'])}  ({s['char_errors']} errors / {s['ref_chars']} reference chars)",
        f"audio: {s['audio_s']} s  processing: {s['processing_s']} s",
    ]
    if s["audio_s"] and s["processing_s"]:
        lines.append(f"processing / audio: {s['processing_s'] / s['audio_s']:.2f}x")
    if s["audio_s_missing"]:
        lines.append(f"note: {s['audio_s_missing']} file(s) had no duration_s in the response")
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--url", default="http://ivrit:8000", help="service base URL (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=Path("eval-results.csv"), help="results CSV (default: %(default)s)")
    ap.add_argument("--language", default="he")
    ap.add_argument("--vad-filter", choices=["true", "false"], default=None,
                    help="send the service's vad_filter form field (default: not sent, service default)")
    ap.add_argument("--beam-size", type=_positive_int, default=None,
                    help="send the service's beam_size form field (default: not sent, service default)")
    ap.add_argument("--timeout", type=float, default=4 * 3600,
                    help="seconds per request; the service is slower than real time (default: %(default)s)")
    ap.add_argument("--retries", type=int, default=3, help="retries on 503 model_loading/queue_full")
    ap.add_argument("--resume", action="store_true",
                    help="keep the ok rows already in --out, skip those files, retry the failed ones")
    ap.add_argument("--max-files", type=int, default=None,
                    help="send at most N files in this run (use with --resume to work in chunks)")
    ap.add_argument("--use-env-proxy", action="store_true",
                    help="honour HTTP(S)_PROXY. Off by default: the service sits on an internal "
                         "Docker network that an outside proxy cannot reach")
    args = ap.parse_args(argv)
    options = {}
    if args.vad_filter is not None:
        options["vad_filter"] = args.vad_filter
    if args.beam_size is not None:
        options["beam_size"] = str(args.beam_size)
    if options:
        print("form fields: " + ", ".join(f"{k}={v}" for k, v in options.items()), flush=True)

    entries = read_manifest(args.manifest)
    keep: list[Row] = []
    if args.resume and args.out.exists():
        keep = [r for r in read_results(args.out) if r.status == "ok"]
        done = {r.audio_path for r in keep}
        entries = [(a, t) for a, t in entries if str(a) not in done]
        print(f"resume: {len(done)} file(s) already scored, {len(entries)} to go", flush=True)
    elif args.out.exists():
        raise SystemExit(f"{args.out} exists; pass --resume to continue it, or choose another --out")
    if args.max_files is not None:
        entries = entries[:args.max_files]

    writer = ResultsWriter(args.out, keep)
    try:
        with httpx.Client(timeout=httpx.Timeout(args.timeout, connect=10), transport=transport,
                          trust_env=args.use_env_proxy) as client:
            evaluate(entries, client, args.url.rstrip("/"), args.language, args.retries,
                     log=lambda m: print(m, flush=True), on_row=writer, options=options)
    finally:
        writer.close()
    rows = read_results(args.out)  # everything in the file, this run and earlier ones
    summary = summarize(rows)
    print(format_summary(summary))
    print(f"results: {args.out}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
