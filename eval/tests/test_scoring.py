"""Text fixtures only."""

import random
import time

import pytest

from run_eval import Row, edit_distance, score, summarize


@pytest.mark.parametrize("ref, hyp, d", [
    ([], [], 0),
    ([], ["a"], 1),
    (["a"], [], 1),
    (["a", "b", "c"], ["a", "b", "c"], 0),
    (["a", "b", "c"], ["a", "x", "c"], 1),        # substitution
    (["a", "b", "c"], ["a", "c"], 1),             # deletion
    (["a", "b", "c"], ["a", "b", "x", "c"], 1),   # insertion
    (list("kitten"), list("sitting"), 3),
])
def test_edit_distance(ref, hyp, d):
    assert edit_distance(ref, hyp) == d


def _dp_distance(ref, hyp):
    """Plain O(n*m) table, kept here as the oracle for the fast version."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def test_edit_distance_matches_dp_table():
    rng = random.Random(1234)
    for _ in range(500):
        alphabet = "אבגד הו"[: rng.randint(1, 7)]
        ref = [rng.choice(alphabet) for _ in range(rng.randint(0, 90))]
        hyp = [rng.choice(alphabet) for _ in range(rng.randint(0, 90))]
        assert edit_distance(ref, hyp) == _dp_distance(ref, hyp), (ref, hyp)


def test_edit_distance_hour_long_transcript_is_fast():
    # ~40k characters is roughly one hour of transcribed Hebrew speech.
    rng = random.Random(42)
    letters = "אבגדהוזחטיכלמנסעפצקרשת "
    ref = [rng.choice(letters) for _ in range(40_000)]
    hyp = list(ref)
    for _ in range(4_000):  # ~10% character noise
        i = rng.randrange(len(hyp))
        op = rng.randrange(3)
        if op == 0:
            hyp[i] = rng.choice(letters)
        elif op == 1:
            del hyp[i]
        else:
            hyp.insert(i, rng.choice(letters))
    start = time.perf_counter()
    d = edit_distance(ref, hyp)
    elapsed = time.perf_counter() - start
    assert 0 < d <= 4_000
    assert elapsed < 5.0, f"took {elapsed:.2f} s"


def test_score_perfect_after_normalization():
    r = score("שָׁלוֹם, עוֹלָם!", "שלום עולם", Row("a"))
    assert (r.wer, r.cer) == (0.0, 0.0)


def test_score_one_substitution():
    r = score("הילד הלך לבית הספר", "הילד הלך לבית הסופר", Row("a"))
    assert (r.ref_words, r.word_errors) == (4, 1)
    assert r.wer == 0.25
    # one inserted character over 18 reference characters (spaces count)
    assert (r.ref_chars, r.char_errors) == (18, 1)
    assert r.cer == pytest.approx(1 / 18)


def test_score_empty_reference():
    assert score("", "", Row("a")).wer == 0.0
    r = score("", "משהו", Row("a"))
    assert r.wer is None and r.word_errors == 1


def test_summary_is_corpus_level_and_skips_failures():
    a = score("א ב ג ד ה ו ז ח ט י", "א ב ג ד ה ו ז ח ט י", Row("long"))  # 0/10
    a.audio_s, a.processing_s = 60.0, 90.0
    b = score("א ב", "א ג", Row("short"))                                  # 1/2
    b.audio_s, b.processing_s = 5.0, 8.0
    failed = Row("bad", status="error", error="HTTP 415: invalid_audio", ref_words=99)
    s = summarize([a, b, failed])
    assert (s["files"], s["ok"], s["failed"]) == (3, 2, 1)
    assert s["wer"] == pytest.approx(1 / 12)  # not mean(0, 0.5) = 0.25
    assert (s["audio_s"], s["processing_s"]) == (65.0, 98.0)


def test_summary_with_no_successful_files_is_not_zero():
    s = summarize([Row("bad", status="error")])
    assert s["wer"] is None and s["cer"] is None
